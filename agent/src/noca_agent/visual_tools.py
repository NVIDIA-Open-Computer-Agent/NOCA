# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local inspection of retained screenshots without desktop mutations."""
from __future__ import annotations

import base64
from io import BytesIO
from typing import Annotated

from PIL import Image
from pydantic import Field
from pydantic_ai import ModelRetry

from .interaction import grid_region


def select_artifact(observation, index: int | None) -> tuple[int, str]:
    """One of an observation's images, in the order they were shown. An action batch
    can return several; by default use the last, which shows the latest state."""
    count = len(observation.artifacts)
    chosen = count - 1 if index is None else index
    if not 0 <= chosen < count:
        raise ModelRetry(f'artifact_index must be between 0 and {count - 1}: this observation has '
                         f'{count} image(s), numbered in the order they were shown.')
    return chosen, observation.artifacts[chosen]


def visual_tools(observations, coordinate_scale: int | None = None):
    def source(identifier):
        observation = next((o for o in observations if o.id == identifier), None)
        if observation is None or not observation.artifacts:
            raise ModelRetry('Use an observation ID containing a saved screenshot.')
        return observation

    async def zoom_screenshot(
        observation_id: str,
        x: Annotated[int, Field(ge=0)], y: Annotated[int, Field(ge=0)],
        width: Annotated[int, Field(gt=0)], height: Annotated[int, Field(gt=0)],
        output_width: Annotated[int, Field(ge=1, le=2048)] = 1024,
        artifact_index: Annotated[int, Field(ge=0)] | None = None,
    ) -> dict:
        """Crop/enlarge an original saved screenshot locally; never capture or change the desktop.

        x/y/width/height use ORIGINAL screenshot pixels. Returned crop pixels must
        be mapped through coordinate_mapping before computer_action; the original
        state still requires freshness validation. Zooms cannot be zoomed again.
        artifact_index picks one image when the observation has several; default: the last.
        """
        observation = source(observation_id)
        if observation.tool == 'zoom_screenshot':
            raise ModelRetry('Crop the original screenshot observation, not an existing zoom.')
        index, path = select_artifact(observation, artifact_index)
        with Image.open(path) as image:
            original_width, original_height = image.size
            if coordinate_scale is not None:
                x, y, width, height = grid_region(image.size, coordinate_scale, x, y, width, height)
            if x + width > original_width or y + height > original_height:
                raise ModelRetry(f'Crop exceeds the original {original_width}x{original_height} screenshot. Correct its bounds.')
            output_height = max(1, round(height * output_width / width))
            if output_height > 2048:
                raise ModelRetry('Zoom height would exceed 2048 pixels; reduce output_width or select a wider region.')
            crop = image.crop((x, y, x+width, y+height)).resize((output_width, output_height), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            crop.save(buffer, format='PNG')
        if coordinate_scale is not None:
            # Use the crop actually shown, including any rounding at pixel boundaries.
            return {'source_observation': observation_id, 'source_artifact_index': index,
                    'coordinate_mapping': {'origin_x': x * coordinate_scale / original_width,
                                           'origin_y': y * coordinate_scale / original_height,
                                           'grid_units_per_crop_unit_x': width / original_width,
                                           'grid_units_per_crop_unit_y': height / original_height},
                    'note': (f'The crop has its own 0-{coordinate_scale} grid. For the original grid use '
                             'x = origin_x + crop_x * grid_units_per_crop_unit_x and likewise for y. '
                             'A crop is retained evidence and cannot refresh the state.'),
                    'screenshot': base64.b64encode(buffer.getvalue()).decode('ascii')}
        return {'source_observation': observation_id, 'source_artifact_index': index,
                'original_size': {'width': original_width, 'height': original_height},
                'coordinate_mapping': {'origin_x': x, 'origin_y': y,
                                       'original_pixels_per_crop_pixel_x': width/output_width,
                                       'original_pixels_per_crop_pixel_y': height/output_height},
                'note': 'Original screenshot x = origin_x + crop_x * original_pixels_per_crop_pixel_x; y likewise. This is retained evidence, not a fresh state.',
                'screenshot': base64.b64encode(buffer.getvalue()).decode('ascii')}

    if coordinate_scale is not None:
        # This function is local to one executor. Keep the integer pixel schema for other models.
        origin = Annotated[float, Field(ge=0, lt=coordinate_scale, allow_inf_nan=False)]
        extent = Annotated[float, Field(gt=0, le=coordinate_scale, allow_inf_nan=False)]
        zoom_screenshot.__annotations__.update(x=origin, y=origin, width=extent, height=extent)
        zoom_screenshot.__doc__ = f"""Crop/enlarge an original saved screenshot locally without changing the desktop.

        x/y/width/height use the original screenshot's 0-{coordinate_scale} grid. output_width is in pixels.
        Use coordinate_mapping to return to the original grid before computer_action. The original state
        still requires freshness validation. Zooms cannot be zoomed again. artifact_index selects an
        image when there are several and defaults to the last.
        """
    return [zoom_screenshot]
