# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded whole-page orientation recovery after semantic OCR failures."""
from __future__ import annotations

import asyncio
import base64
import io
import httpx
from dataclasses import replace

from .regions import BBOX_SCALE
from .result import TranscribedPages

# Most misoriented scans are upside down. Keep full layout and try each remaining
# quarter turn at most once; transport/auth failures do not justify rotations.
ROTATIONS = (180, 90, 270)
RECOVERABLE_CODES = frozenset({"token_limit", "empty_output", "repetitive_output"})


def rotate_image(encoded: str, degrees: int) -> str:
    from PIL import Image
    operation = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                 270: Image.Transpose.ROTATE_270}[degrees]
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        with image.transpose(operation) as rotated:
            output = io.BytesIO()
            rotated.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def original_box(box, degrees):
    """Invert Pillow's counterclockwise rotation in normalized page coordinates."""
    if box is None:
        return None
    scale = BBOX_SCALE
    if (len(box) != 4 or any(type(v) is not int for v in box)
            or not 0 <= box[0] < box[2] <= scale or not 0 <= box[1] < box[3] <= scale):
        return None
    x0, y0, x1, y1 = box
    if degrees == 180:
        return scale-x1, scale-y1, scale-x0, scale-y0
    if degrees == 90:
        return scale-y1, x0, scale-y0, x1
    if degrees == 270:
        return y0, scale-x1, y1, scale-x0
    raise ValueError("Unsupported OCR rotation")


async def recover_orientations(images_b64, pages, transcribe):
    """Recover only omitted pages; never replace a successful original transcript.

    ``transcribe`` performs one normal provider-chain request for a single image.
    It must not call this recovery wrapper recursively. Existing provider/client
    semaphores continue to bound inference concurrency across documents.
    """
    output = TranscribedPages(pages, attempts={k: list(v) for k, v in getattr(pages, "attempts", {}).items()})
    complete = {page.request_index for page in pages}
    for index, image in enumerate(images_b64):
        attempts = output.attempts.get(index, [])
        if index in complete or not any(a.get("code") in RECOVERABLE_CODES for a in attempts):
            continue
        for degrees in ROTATIONS:
            rotated = await asyncio.to_thread(rotate_image, image, degrees)
            try:
                recovered = await transcribe(rotated)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                code = "timeout" if isinstance(error, (TimeoutError, httpx.TimeoutException)) else "provider_failure"
                output.attempts.setdefault(index, []).append({"success": False,
                    "code": code, "rotation_degrees": degrees, "finish_reason": "error"})
                break
            output.attempts.setdefault(index, []).extend(
                {**attempt, "rotation_degrees": degrees}
                for attempt in getattr(recovered, "attempts", {}).get(0, []))
            page = next((p for p in recovered if p.request_index == 0 and p.content.strip()), None)
            if page is not None:
                output.append(replace(page, request_index=index, rotation_degrees=degrees,
                    regions=tuple(replace(region, bbox=original_box(region.bbox, degrees))
                                  for region in page.regions)))
                break
            # Do not multiply transport or provider outages by trying orientations.
            if not any(a.get("code") in RECOVERABLE_CODES
                       for a in getattr(recovered, "attempts", {}).get(0, [])):
                break
    output.sort(key=lambda page: page.request_index)
    return output
