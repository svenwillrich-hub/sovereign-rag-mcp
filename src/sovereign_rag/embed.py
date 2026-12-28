"""Vectors without a cloud. Two ways, both on your own hardware.

``Lsa`` needs no model at all: it learns from your documents which words occur together.
``Ollama`` uses a neural embedding model on a local or internal machine.
"""

import ipaddress
import json
import re
import urllib.request
from collections import Counter
from typing import Protocol
from urllib.parse import urlsplit

import numpy as np

STOP = set("a an and are as at be by can do does for from has have how i if in is it its me my "
           "no not of on or our she he so than that the their them then there these they this to "
           "up us was we what when where which who will with you your".split())


def terms(text: str) -> list[str]:
    """Lower-case words with a light stemmer, so that invoices, invoice and invoiced meet."""
    result = []
    for w in re.findall(r"[^\W_]+", text.lower()):
        if w in STOP:
            continue
        for ending in ("ings", "ing", "ies", "ied", "ed", "es", "s", "ly"):
            if w.endswith(ending) and len(w) - len(ending) >= 3:
                w = w[: -len(ending)] + ("y" if ending in ("ies", "ied") else "")
                break
        result.append(w.rstrip("e") if len(w) > 3 else w)
    return result


def unit(m: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(length > 0, length, 1)


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> np.ndarray: ...
    def embed(self, text: str) -> np.ndarray: ...
    def state(self) -> dict: ...


class Lsa:
    name = "lsa"

    def __init__(self, state: dict | None = None, dimensions: int = 64):
        self.dimensions = dimensions
        if state:
            self.vocabulary = {w: i for i, w in enumerate(state["words"])}
            self.idf = np.array(state["idf"], dtype=np.float32)
            self.basis = np.array(state["basis"], dtype=np.float32)

    def fit(self, texts: list[str]) -> np.ndarray:
        documents = [Counter(terms(t)) for t in texts]
        frequency = Counter(w for d in documents for w in d)
        self.vocabulary = {w: i for i, w in enumerate(sorted(frequency))}
        n = len(texts)
        self.idf = np.array([np.log((1 + n) / (1 + frequency[w])) + 1 for w in self.vocabulary],
                            dtype=np.float32)
        matrix = np.stack([self._weights(d) for d in documents])
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        self.basis = vt[: self.dimensions].T
        return unit(matrix @ self.basis)

    def embed(self, text: str) -> np.ndarray:
        return unit(self._weights(Counter(terms(text))) @ self.basis)

    def _weights(self, counts: Counter) -> np.ndarray:
        row = np.zeros(len(self.vocabulary), dtype=np.float32)
        for word, count in counts.items():
            if (i := self.vocabulary.get(word)) is not None:
                row[i] = (1 + np.log(count)) * self.idf[i]
        return unit(row)

    def state(self) -> dict:
        return {"words": list(self.vocabulary), "idf": self.idf.tolist(),
                "basis": self.basis.tolist()}


class NotPrivate(ValueError):
    """The address could leave the own network."""


def require_private(url: str) -> str:
    """Accept only localhost and private IP addresses.

    Names other than localhost are refused, because a name can point anywhere tomorrow.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https"):
        raise NotPrivate(f"{url} is not an HTTP address")
    if host != "localhost":
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise NotPrivate(f"Use an IP address instead of the name '{host}'") from None
        if not (address.is_loopback or address.is_private) or address.is_unspecified:
            raise NotPrivate(f"{host} is a public address")
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect could lead outside


class Ollama:
    def __init__(self, model: str, url: str = "http://localhost:11434"):
        self.model, self.url, self.name = model, require_private(url), f"ollama:{model}"
        # No proxy from the environment, no redirects: the text goes to this address only.
        self._open = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect()).open

    def _request(self, texts: list[str]) -> np.ndarray:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        request = urllib.request.Request(f"{self.url}/api/embed", body,
                                         {"Content-Type": "application/json"})
        with self._open(request, timeout=120) as reply:
            return unit(np.array(json.load(reply)["embeddings"], dtype=np.float32))

    def fit(self, texts: list[str]) -> np.ndarray:
        return np.concatenate([self._request(texts[i:i + 32]) for i in range(0, len(texts), 32)])

    def embed(self, text: str) -> np.ndarray:
        return self._request([text])[0]

    def state(self) -> dict:
        return {"model": self.model, "url": self.url}
