# SPDX-License-Identifier: AGPL-3.0-only
import asyncio
import base64
import io
import logging
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw
from memorylayer_saas.services.transcription.orientation import recover_orientations, original_box, rotate_image
from memorylayer_saas.services.transcription.result import TranscribedPage, TranscribedPages
from memorylayer_saas.services.transcription.regions import PageRegion
from memorylayer_saas.services.transcription.service import EmbedServerTranscriptionService, DirectTranscriptionService
from memorylayer_saas.services.document.page_layout import layout_metadata
from memorylayer_document_layout import locate_quote


def image():
    im = Image.new("RGB", (200, 300), "white")
    ImageDraw.Draw(im).rectangle((20, 30, 59, 89), fill="black")
    data=io.BytesIO();im.save(data,format="PNG")
    return base64.b64encode(data.getvalue()).decode()


def failed(code="token_limit", index=0):
    return TranscribedPages(attempts={index:[{"success":False,"code":code}]})


def success(index=0):
    return TranscribedPages([TranscribedPage(index,"Synthetic amount: 125","ocr",
        regions=(PageRegion("text",(100,100,300,300),"Synthetic amount: 125"),),
        raw_content="synthetic raw",provider="ocr",output_contract="deepseek_ocr")],
        attempts={index:[{"success":True,"code":""}]})


@pytest.mark.parametrize("degrees,box",[(180,(700,700,900,900)),(90,(700,100,900,300)),(270,(100,700,300,900))])
def test_boxes_map_back_to_original_pixels(degrees,box):
    assert original_box((100,100,300,300),degrees)==box
    assert original_box(None,degrees) is None
    assert original_box((-1,0,100,100),degrees) is None


@pytest.mark.parametrize("degrees",[90,180,270])
def test_full_image_pixels_are_preserved_and_geometry_matches_rotation(degrees):
    raw=image();rotated=rotate_image(raw,degrees)
    with Image.open(io.BytesIO(base64.b64decode(rotated))) as im:
        # Locate the transformed black rectangle and verify the inverse mapping.
        import PIL.ImageOps
        bbox=PIL.ImageOps.invert(im.convert("L")).getbbox()
        normalized=tuple(round(v/(im.width if i%2==0 else im.height)*1000) for i,v in enumerate(bbox))
        restored=original_box(normalized,degrees)
        assert all(abs(a-b)<=2 for a,b in zip(restored,(100,100,300,300)))
        assert im.size==((300,200) if degrees in (90,270) else (200,300))


@pytest.mark.asyncio
async def test_successful_page_never_costs_extra_calls():
    retry=AsyncMock();result=await recover_orientations([image()],success(),retry)
    assert result[0].rotation_degrees==0
    retry.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("code",["timeout","provider_failure",""])
async def test_outages_do_not_trigger_rotations(code):
    retry=AsyncMock();assert not await recover_orientations([image()],failed(code),retry)
    retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_upside_down_recovery_preserves_source_image_and_highlights():
    raw=image();retry=AsyncMock(return_value=success())
    result=await recover_orientations([raw],failed(),retry);page=result[0]
    retry.assert_awaited_once_with(rotate_image(raw,180))
    assert page.rotation_degrees==180 and page.raw_content=="synthetic raw"
    assert len(result.attempts[0])==2 and result.attempts[0][-1]["rotation_degrees"]==180
    layout=layout_metadata(page,base64.b64decode(raw))
    assert layout["ocr_rotation_degrees"]==180 and layout["raw_ocr_coordinate_space"]=="rotated_image"
    assert (layout["image_width"],layout["image_height"])==(200,300)
    assert locate_quote("Synthetic amount: 125",page.content,layout)[0]["bbox"]==[.7,.7,.9,.9]


@pytest.mark.asyncio
async def test_all_rotations_are_bounded_and_no_failure_placeholder_published():
    retry=AsyncMock(side_effect=[failed(),failed(),failed()]);raw=image()
    result=await recover_orientations([raw],failed(),retry)
    assert result==[] and retry.await_count==3
    assert [a["rotation_degrees"] for a in result.attempts[0][1:]]==[180,90,270]


@pytest.mark.asyncio
async def test_rotation_failure_cannot_discard_completed_sibling():
    pages=success(1);pages.attempts[0]=failed().attempts[0]
    retry=AsyncMock(side_effect=TimeoutError("private upstream"))
    result=await recover_orientations([image(),image()],pages,retry)
    assert [p.request_index for p in result]==[1]
    assert result.attempts[0][-1]["code"]=="timeout" and "private" not in str(result.attempts)
    retry.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancellation_propagates_without_another_model_call():
    retry=AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):await recover_orientations([image()],failed(),retry)
    retry.assert_awaited_once()


@pytest.mark.asyncio
async def test_embed_adapter_recovers_using_existing_provider_chain_and_prompt():
    embed=AsyncMock();embed.transcribe_pages.side_effect=[{"results":[{"page_index":0,"success":False,
        "attempts":[{"success":False,"finish_reason":"length"}]}]},
        {"results":[{"page_index":0,"success":True,"content":"Recovered text","model_used":"fallback"}]}]
    svc=EmbedServerTranscriptionService(embed,logging.getLogger("test"));raw=image()
    result=await svc.transcribe_pages([raw],system_prompt="test prompt",max_tokens=2048)
    assert result[0].rotation_degrees==180 and result[0].model=="fallback"
    assert embed.transcribe_pages.await_count==2
    assert embed.transcribe_pages.await_args.kwargs=={"system_prompt":"test prompt","max_tokens":2048}


@pytest.mark.asyncio
async def test_direct_adapter_reuses_same_cascade_and_restores_original_geometry():
    cascade=AsyncMock();cascade.transcribe_pages.side_effect=[failed(),success()]
    svc=DirectTranscriptionService(cascade,logging.getLogger("test"))
    result=await svc.transcribe_pages([image()])
    assert result[0].rotation_degrees==180 and result[0].regions[0].bbox==(700,700,900,900)


@pytest.mark.asyncio
async def test_sideways_page_tries_next_orientation_and_keeps_batch_index():
    original=success(0);original.attempts[1]=failed().attempts[0]
    retry=AsyncMock(side_effect=[failed("empty_output"),success()])
    result=await recover_orientations([image(),image()],original,retry)
    assert [p.request_index for p in result]==[0,1]
    assert result[0].rotation_degrees==0 and result[1].rotation_degrees==90
    assert retry.await_count==2 and result[1].regions[0].bbox==(700,100,900,300)


@pytest.mark.asyncio
async def test_figure_captioner_receives_original_page_coordinates_after_recovery():
    from dataclasses import replace
    page=replace(success()[0],regions=(PageRegion("image",(100,100,300,300),""),),content="[figure 1]")
    cascade=AsyncMock();cascade.transcribe_pages.side_effect=[failed(),TranscribedPages([page])]
    captioner=AsyncMock();captioner.caption_page_figures.return_value={1:"Synthetic figure"}
    service=DirectTranscriptionService(cascade,logging.getLogger("test"),captioner=captioner)
    result=await service.transcribe_pages([image()])
    assert result[0].content=="[figure 1: Synthetic figure]"
    assert captioner.caption_page_figures.await_args.args[0][0].bbox==(700,700,900,900)
