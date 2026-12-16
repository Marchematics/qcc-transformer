"""Exact paged causal attention over a cold KV address space.

This is the correctness-oriented primitive behind bounded-HBM ingestion.  A
PagedKVBank stores historical KV pages on a cold device (normally CPU), stages
only a bounded number of historical tokens on the resident device, and combines
each page's exact softmax partition with an online log-sum-exp reduction.

The implementation is intentionally simple and device-agnostic.  It is a
reference oracle for future CUDA/Triton kernels and HF/vLLM integrations.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math

import torch


@dataclass
class KVPage:
    page_id: int
    start: int
    end: int
    keys: torch.Tensor
    values: torch.Tensor

    @property
    def tokens(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class PagedAttentionReport:
    logical_tokens_before: int
    query_tokens: int
    pages_touched: int
    page_faults: int
    cache_hits: int
    bytes_transferred: int
    resident_tokens: int
    peak_resident_tokens: int


@dataclass(frozen=True)
class RoutedPageReport:
    active_page_ids: tuple[int, ...]
    logical_tokens_before: int
    score_mode: str
    page_fraction_touched: float
    page_faults: int
    cache_hits: int
    bytes_transferred: int
    resident_tokens: int
    peak_resident_tokens: int
    all_history_touched: bool


class PagedKVBank:
    """Lossless historical KV with bounded simultaneous resident history.

    Shapes:
      keys:   [kv_heads, tokens, key_dim]
      values: [kv_heads, tokens, value_dim]
      query:  [query_heads, query_tokens, key_dim]

    query_heads may be an integer multiple of kv_heads (GQA/MQA).  Current
    chunk KV is supplied separately and does not count toward the historical
    resident budget; chunk size is the activation-memory knob.
    """

    def __init__(
        self,
        *,
        page_size: int = 128,
        resident_token_budget: int = 4096,
        cold_device: str | torch.device = "cpu",
        resident_device: str | torch.device = "cpu",
    ) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if resident_token_budget < page_size:
            raise ValueError(
                "resident_token_budget must fit at least one complete page"
            )
        self.page_size = int(page_size)
        self.resident_token_budget = int(resident_token_budget)
        self.cold_device = torch.device(cold_device)
        self.resident_device = torch.device(resident_device)

        self._pages: dict[int, KVPage] = {}
        self._resident: OrderedDict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = OrderedDict()
        self._resident_tokens = 0
        self._peak_resident_tokens = 0
        self._logical_tokens = 0
        self._kv_heads: int | None = None
        self._key_dim: int | None = None
        self._value_dim: int | None = None

        self._page_faults = 0
        self._cache_hits = 0
        self._bytes_transferred = 0

    @property
    def logical_tokens(self) -> int:
        return self._logical_tokens

    @property
    def page_count(self) -> int:
        return len(self._pages)

    @property
    def resident_tokens(self) -> int:
        return self._resident_tokens

    @property
    def peak_resident_tokens(self) -> int:
        return self._peak_resident_tokens

    @property
    def resident_page_ids(self) -> tuple[int, ...]:
        return tuple(self._resident.keys())

    def clear(self) -> None:
        self._pages.clear()
        self._resident.clear()
        self._resident_tokens = 0
        self._peak_resident_tokens = 0
        self._logical_tokens = 0
        self._kv_heads = None
        self._key_dim = None
        self._value_dim = None
        self._page_faults = 0
        self._cache_hits = 0
        self._bytes_transferred = 0

    def evict_resident(self) -> None:
        """Evict hot history without changing the logical cold context."""
        self._resident.clear()
        self._resident_tokens = 0

    def _validate_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        if keys.ndim != 3 or values.ndim != 3:
            raise ValueError(
                "keys and values must have shape [kv_heads, tokens, dim]"
            )
        if keys.shape[:2] != values.shape[:2]:
            raise ValueError(
                "keys and values must have identical [kv_heads, tokens]"
            )
        kv_heads = int(keys.shape[0])
        key_dim = int(keys.shape[2])
        value_dim = int(values.shape[2])
        if self._kv_heads is None:
            self._kv_heads = kv_heads
            self._key_dim = key_dim
            self._value_dim = value_dim
        elif (
            kv_heads != self._kv_heads
            or key_dim != self._key_dim
            or value_dim != self._value_dim
        ):
            raise ValueError("KV shape changed within one PagedKVBank")

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[int, ...]:
        """Copy new historical KV into lossless cold pages.

        Feeding page-sized or otherwise bounded chunks makes ingestion peak
        accelerator history independent of total logical context length.
        """
        self._validate_kv(keys, values)
        tokens = int(keys.shape[1])
        if tokens == 0:
            return ()

        created: list[int] = []
        for offset in range(0, tokens, self.page_size):
            end_offset = min(tokens, offset + self.page_size)
            k = (
                keys[:, offset:end_offset]
                .detach()
                .to(self.cold_device)
                .contiguous()
                .clone()
            )
            v = (
                values[:, offset:end_offset]
                .detach()
                .to(self.cold_device)
                .contiguous()
                .clone()
            )
            page_id = len(self._pages)
            start = self._logical_tokens
            end = start + int(k.shape[1])
            self._pages[page_id] = KVPage(
                page_id=page_id,
                start=start,
                end=end,
                keys=k,
                values=v,
            )
            self._logical_tokens = end
            created.append(page_id)
        return tuple(created)

    def _ensure_resident(
        self,
        page_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if page_id in self._resident:
            pair = self._resident.pop(page_id)
            self._resident[page_id] = pair
            self._cache_hits += 1
            return pair

        page = self._pages[page_id]
        while (
            self._resident
            and self._resident_tokens + page.tokens
            > self.resident_token_budget
        ):
            old_id, _ = self._resident.popitem(last=False)
            self._resident_tokens -= self._pages[old_id].tokens

        k = page.keys.to(self.resident_device)
        v = page.values.to(self.resident_device)
        self._resident[page_id] = (k, v)
        self._resident_tokens += page.tokens
        self._peak_resident_tokens = max(
            self._peak_resident_tokens,
            self._resident_tokens,
        )
        self._page_faults += 1
        self._bytes_transferred += (
            page.keys.numel() * page.keys.element_size()
            + page.values.numel() * page.values.element_size()
        )
        return k, v

    @staticmethod
    def _expand_kv_heads(
        x: torch.Tensor,
        query_heads: int,
    ) -> torch.Tensor:
        kv_heads = int(x.shape[0])
        if query_heads % kv_heads:
            raise ValueError(
                "query_heads must be an integer multiple of kv_heads"
            )
        group = query_heads // kv_heads
        if group == 1:
            return x
        return x.repeat_interleave(group, dim=0)

    @staticmethod
    def _partition(
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        scale: float,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # logits: [heads, query_tokens, key_tokens]
        logits = torch.einsum(
            "htd,hsd->hts",
            query.float(),
            keys.float(),
        ) * scale
        if mask is not None:
            logits = logits.masked_fill(
                ~mask.unsqueeze(0),
                -torch.inf,
            )

        page_max = logits.amax(dim=-1)
        weights = torch.exp(logits - page_max.unsqueeze(-1))
        z = weights.sum(dim=-1)
        numerator = torch.einsum(
            "hts,hsd->htd",
            weights,
            values.float(),
        )
        return page_max, z, numerator

    @staticmethod
    def _combine(
        running_max: torch.Tensor | None,
        running_z: torch.Tensor | None,
        running_num: torch.Tensor | None,
        part_max: torch.Tensor,
        part_z: torch.Tensor,
        part_num: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if running_max is None:
            return part_max, part_z, part_num
        assert running_z is not None and running_num is not None
        new_max = torch.maximum(running_max, part_max)
        old_factor = torch.exp(running_max - new_max)
        new_factor = torch.exp(part_max - new_max)
        return (
            new_max,
            running_z * old_factor + part_z * new_factor,
            running_num * old_factor.unsqueeze(-1)
            + part_num * new_factor.unsqueeze(-1),
        )

    def attend_causal_chunk(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, PagedAttentionReport]:
        """Exact Full-KV causal attention for one current chunk.

        Historical pages are streamed through the resident cache.  All history
        precedes every query in the current chunk.  The current chunk partition
        uses the normal lower-triangular causal mask.  Partition outputs are
        combined exactly with online log-sum-exp.
        """
        self._validate_kv(current_keys, current_values)
        if query.ndim != 3:
            raise ValueError(
                "query must have shape [query_heads, query_tokens, key_dim]"
            )
        if int(query.shape[1]) != int(current_keys.shape[1]):
            raise ValueError(
                "query and current KV must have the same token count"
            )
        if self._key_dim is None or int(query.shape[2]) != self._key_dim:
            raise ValueError("query key dimension does not match stored KV")

        query_heads = int(query.shape[0])
        if self._kv_heads is None or query_heads % self._kv_heads:
            raise ValueError(
                "query_heads must be an integer multiple of kv_heads"
            )
        scale = float(
            1.0 / math.sqrt(self._key_dim)
            if scale is None
            else scale
        )

        q = query.detach().to(self.resident_device)
        current_k = self._expand_kv_heads(
            current_keys.detach().to(self.resident_device),
            query_heads,
        )
        current_v = self._expand_kv_heads(
            current_values.detach().to(self.resident_device),
            query_heads,
        )

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        running_max = running_z = running_num = None
        pages_touched = 0

        for page_id in sorted(self._pages):
            k, v = self._ensure_resident(page_id)
            k = self._expand_kv_heads(k, query_heads)
            v = self._expand_kv_heads(v, query_heads)
            part = self._partition(
                q,
                k,
                v,
                scale=scale,
                mask=None,
            )
            running_max, running_z, running_num = self._combine(
                running_max,
                running_z,
                running_num,
                *part,
            )
            pages_touched += 1

        tokens = int(query.shape[1])
        causal = torch.arange(
            tokens,
            device=self.resident_device,
        ).view(-1, 1) >= torch.arange(
            tokens,
            device=self.resident_device,
        ).view(1, -1)
        current_part = self._partition(
            q,
            current_k,
            current_v,
            scale=scale,
            mask=causal,
        )
        running_max, running_z, running_num = self._combine(
            running_max,
            running_z,
            running_num,
            *current_part,
        )
        assert running_z is not None and running_num is not None
        output = running_num / running_z.unsqueeze(-1)

        return output, PagedAttentionReport(
            logical_tokens_before=self._logical_tokens,
            query_tokens=tokens,
            pages_touched=pages_touched,
            page_faults=self._page_faults - start_faults,
            cache_hits=self._cache_hits - start_hits,
            bytes_transferred=self._bytes_transferred - start_bytes,
            resident_tokens=self._resident_tokens,
            peak_resident_tokens=self._peak_resident_tokens,
        )

    def attend_decode_pages(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        page_ids,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, RoutedPageReport]:
        """One-token exact attention over an externally routed page set.

        The bank stores no routing metadata. This is the consumer primitive for
        a shared page table produced by another layer.
        """
        if query.ndim != 2:
            raise ValueError("query must have shape [query_heads, key_dim]")
        if current_keys.ndim != 2 or current_values.ndim != 2:
            raise ValueError(
                "current_keys/current_values must have shape [kv_heads, dim]"
            )
        ck = current_keys[:, None, :]
        cv = current_values[:, None, :]
        self._validate_kv(ck, cv)
        assert self._key_dim is not None and self._kv_heads is not None
        if int(query.shape[1]) != self._key_dim:
            raise ValueError("query dimension does not match stored keys")
        query_heads = int(query.shape[0])
        if query_heads % self._kv_heads:
            raise ValueError(
                "query_heads must be an integer multiple of kv_heads"
            )
        scale = float(
            1.0 / math.sqrt(self._key_dim)
            if scale is None
            else scale
        )

        selected: list[int] = []
        seen: set[int] = set()
        for raw in page_ids:
            pid = int(raw)
            if pid in seen:
                continue
            if pid not in self._pages:
                raise IndexError(f"routed page {pid} is not present")
            selected.append(pid)
            seen.add(pid)

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        q = query.detach().to(self.resident_device).float()[:, None, :]
        current_k = self._expand_kv_heads(
            ck.detach().to(self.resident_device),
            query_heads,
        )
        current_v = self._expand_kv_heads(
            cv.detach().to(self.resident_device),
            query_heads,
        )
        running_max, running_z, running_num = self._partition(
            q,
            current_k,
            current_v,
            scale=scale,
            mask=None,
        )
        running_max = running_max[:, 0]
        running_z = running_z[:, 0]
        running_num = running_num[:, 0, :]

        for pid in selected:
            k, v = self._ensure_resident(pid)
            k = self._expand_kv_heads(k, query_heads)
            v = self._expand_kv_heads(v, query_heads)
            part_max, part_z, part_num = self._partition(
                q,
                k,
                v,
                scale=scale,
                mask=None,
            )
            running_max, running_z, running_num = self._combine(
                running_max,
                running_z,
                running_num,
                part_max[:, 0],
                part_z[:, 0],
                part_num[:, 0, :],
            )

        output = running_num / running_z[:, None]
        total_pages = len(self._pages)
        return output, RoutedPageReport(
            active_page_ids=tuple(selected),
            logical_tokens_before=self.logical_tokens,
            score_mode="shared_route",
            page_fraction_touched=(
                len(selected) / total_pages if total_pages else 0.0
            ),
            page_faults=self._page_faults - start_faults,
            cache_hits=self._cache_hits - start_hits,
            bytes_transferred=self._bytes_transferred - start_bytes,
            resident_tokens=self.resident_tokens,
            peak_resident_tokens=self.peak_resident_tokens,
            all_history_touched=len(selected) == total_pages,
        )

    def attend_decode_pages_and_append(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        page_ids,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, RoutedPageReport]:
        output, report = self.attend_decode_pages(
            query,
            current_keys,
            current_values,
            page_ids,
            scale=scale,
        )
        self.append(
            current_keys[:, None, :],
            current_values[:, None, :],
        )
        return output, report

    def attend_and_append(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, PagedAttentionReport]:
        """Attend exactly, then persist the current chunk as cold history."""
        output, report = self.attend_causal_chunk(
            query,
            current_keys,
            current_values,
            scale=scale,
        )
        self.append(current_keys, current_values)
        return output, report
