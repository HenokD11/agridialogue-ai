"""Client for the HaFAS fertilizer service, with a mock. Tests use a stand-in; this repository makes no live call by itself.

HaFAS is the service the live bot calls `fertilizer_api` (confirmed by the project owner, 23 December 2026).
"""
from __future__ import annotations

import json
import math
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol

# HaFAS has no maize layer yet. As in the live bot, maize comes from the older DST service (owner's decision, 23 December 2026)
# and is always labelled as such. Other crops go to an expert.
HAFAS_CROPS = frozenset({"teff", "wheat", "sorghum"})
CROPS = HAFAS_CROPS | {"maize"}


class HafasError(RuntimeError):
    pass


@dataclass(frozen=True)
class Rate:
    crop: str
    text: str
    version: str
    source: str = "HaFAS"
    text_am: str = ""


class HafasClient(Protocol):
    def rate(self, crop: str, latitude: float, longitude: float) -> Rate: ...


class MockHafas:
    """Returns a placeholder without a real rate, or fails on request, so the bot flow can be tested."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail, self.calls = fail, []

    def rate(self, crop: str, latitude: float, longitude: float) -> Rate:
        self.calls.append(crop)
        if self.fail:
            raise self.fail
        source = "HaFAS" if crop in HAFAS_CROPS else "DST"
        return Rate(crop, f"[MOCK: the {source} rate for {crop} at this place would appear here]", "mock", source)


LIMIT = 1000  # kg per hectare; anything above this is treated as a broken reply


def _wording(crop: str, urea: float, dap: float, version: str, source: str) -> Rate:
    if not all(math.isfinite(x) and 0 <= x <= LIMIT for x in (urea, dap)):
        raise HafasError("reply failed checks")
    return Rate(crop, f"{source} estimate for {crop} at your location: Urea {urea:.0f} kg and DAP {dap:.0f} kg per hectare.", version, source,
                f"የ{source} ግምት ለቦታዎ፦ ዩሪያ {urea:.0f} ኪ.ግ እና ዳፕ {dap:.0f} ኪ.ግ በሄክታር።")


def _post(url: str, body: dict, key: str, timeout: float) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **({"X-API-Key": key} if key else {})})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


class HafasApi:
    """POST {url}/v1/recommendation. Sends the crop and the location only: no message text and no user id."""

    def __init__(self, url: str, key: str, timeout: float = 15, post=_post) -> None:
        self.url, self.key, self.timeout, self.post = url.rstrip("/"), key, timeout, post

    def rate(self, crop: str, latitude: float, longitude: float) -> Rate:
        reply = self.post(self.url + "/v1/recommendation", {"crop": crop, "latitude": latitude, "longitude": longitude}, self.key, self.timeout)
        try:
            urea, dap = (float(reply["recommendation"][k]) for k in ("urea_kg_ha", "dap_kg_ha"))
            version, same = str(reply["source_raster"]), reply["crop"] == crop
        except (KeyError, TypeError, ValueError) as error:
            raise HafasError("unreadable reply") from error
        if not same:
            raise HafasError("reply is for another crop")
        return _wording(crop, urea, dap, version, "HaFAS")


class DstApi:
    """POST {url}/predict_api3, the older service the live bot uses for maize. Returns N and P2O5, converted as the bot does."""

    def __init__(self, url: str, timeout: float = 15, post=_post) -> None:
        self.url, self.timeout, self.post = url.rstrip("/"), timeout, post

    def rate(self, crop: str, latitude: float, longitude: float) -> Rate:
        body = {"request": {"latitude": latitude, "longitude": longitude, "params": {"crop": crop, "landscape_strata": ""}}}
        reply = self.post(self.url + "/predict_api3", body, "", self.timeout)
        found = re.search(r"N\s*(\d+(?:\.\d+)?)\s*P\s*(\d+(?:\.\d+)?)", str(reply.get("Nutrients", "")) if isinstance(reply, dict) else "", re.I)
        if not found:
            raise HafasError("unreadable reply")
        n, p2o5 = map(float, found.groups())
        dap = p2o5 / 0.46
        return _wording(crop, max(n - dap * 0.18, 0) / 0.46, dap, "predict_api3", "DST")


class RateServices:
    """One client per crop, so each rate carries the name of the service it came from."""

    def __init__(self, hafas: HafasClient, dst: HafasClient) -> None:
        self.hafas, self.dst = hafas, dst

    def rate(self, crop: str, latitude: float, longitude: float) -> Rate:
        return (self.hafas if crop in HAFAS_CROPS else self.dst).rate(crop, latitude, longitude)


def get_rate(client: HafasClient | None, crop: str | None, place: tuple[float, float] | None) -> Rate | None:
    """A rate, or None for every failure. The caller must then escalate; nothing here guesses."""
    if client is None or crop not in CROPS or place is None:
        return None
    try:
        result = client.rate(crop, *place)
    except Exception:  # timeout, network, bad reply: all mean "ask a person"
        return None
    return result if isinstance(result, Rate) and result.crop == crop and result.text.strip() else None
