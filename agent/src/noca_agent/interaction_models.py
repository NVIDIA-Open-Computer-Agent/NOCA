# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent tool schemas for the Computer Interaction v1 action contract.

Verified against the original controller repository at main-ax (852fe1a).
These models describe inputs. The service validates state, checks capabilities
and handles action admission and execution.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Point(Input):
    space: Literal["capture_px", "model_px", "desktop_px", "display_px"]
    x: float
    y: float


class PointTarget(Input):
    point: Point


class Region(Point):
    width: float = Field(gt=0, le=1_000_000_000)
    height: float = Field(gt=0, le=1_000_000_000)
    anchor: Literal["center", "top_left", "top", "top_right", "left", "right",
                    "bottom_left", "bottom", "bottom_right"] = "center"


class RegionTarget(Input):
    region: Region


class RefTarget(Input):
    ref: str = Field(max_length=128, pattern=r"^@e[1-9][0-9]*$")


class FocusedTarget(Input):
    focused: Literal[True]


PointerTarget = PointTarget | RegionTarget
Button = Literal["left", "right", "middle"]


class Click(Input):
    action: Literal["click"]
    target: RefTarget | PointerTarget
    button: Button = "left"
    count: int = Field(default=1, ge=1, le=3)
    interval_ms: int = Field(default=100, ge=0, le=10_000)


class Move(Input):
    action: Literal["move_pointer"]
    target: PointerTarget
    duration_ms: int = Field(default=0, ge=0, le=120_000)


class MouseDown(Input):
    action: Literal["mouse_down"]
    target: PointerTarget
    button: Button = "left"


class MouseUp(Input):
    action: Literal["mouse_up"]
    button: Button = "left"


class Drag(Input):
    action: Literal["drag"]
    from_: PointerTarget = Field(alias="from")
    to: PointerTarget
    button: Button = "left"
    duration_ms: int = Field(default=800, ge=0, le=120_000)
    steps: int = Field(default=20, ge=1, le=10_000)


class Scroll(Input):
    action: Literal["scroll"]
    target: RefTarget | PointerTarget
    direction: Literal["up", "down", "left", "right"]
    amount: int = Field(ge=1, le=10_000)


class ScrollDelta(Input):
    action: Literal["scroll_delta"]
    target: PointerTarget
    delta_x: int = Field(ge=-1_000_000, le=1_000_000)
    delta_y: int = Field(ge=-1_000_000, le=1_000_000)

    @model_validator(mode="after")
    def nonzero(self):
        if self.delta_x == self.delta_y == 0:
            raise ValueError("at least one scroll delta must be nonzero")
        return self


class TypeText(Input):
    action: Literal["type_text"]
    target: RefTarget | FocusedTarget
    text: str = Field(max_length=65_536)
    interval_ms: int = Field(default=0, ge=0, le=10_000)
    replace: bool = False


class KeyPress(Input):
    action: Literal["key_press"]
    target: FocusedTarget
    key: str = Field(min_length=1, max_length=64)
    presses: int = Field(default=1, ge=1, le=1_000)
    interval_ms: int = Field(default=0, ge=0, le=10_000)


class Hotkey(Input):
    action: Literal["hotkey"]
    target: FocusedTarget
    keys: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(min_length=1, max_length=32)


class HoldKey(Input):
    action: Literal["hold_key"]
    target: FocusedTarget
    key: str = Field(min_length=1, max_length=64)
    duration_ms: int = Field(ge=1, le=120_000)


class ClipboardText(Input):
    media_type: Literal["text/plain"] = "text/plain"
    encoding: Literal["utf8"] = "utf8"
    data: str = Field(max_length=65_536)
    decoded_bytes: int = Field(ge=0, le=67_108_864)

    @model_validator(mode="after")
    def valid_size(self):
        if len(self.data.encode("utf-8")) != self.decoded_bytes:
            raise ValueError("decoded_bytes must equal the UTF-8 byte length")
        return self


class ClipboardPaste(Input):
    action: Literal["clipboard_write_and_paste"]
    target: FocusedTarget
    content: ClipboardText


class SemanticAction(Input):
    action: Literal["press", "focus", "select", "expand", "collapse", "invoke"]
    target: RefTarget


class SetText(Input):
    action: Literal["set_text"]
    target: RefTarget
    text: str = Field(max_length=65_536)


class SetValue(Input):
    action: Literal["set_value"]
    target: RefTarget
    value: str | bool | int | float | None


class Increment(Input):
    action: Literal["increment", "decrement"]
    target: RefTarget
    amount: int = Field(default=1, ge=1, le=10_000)


Action = Annotated[
    Click | Move | MouseDown | MouseUp | Drag | Scroll | ScrollDelta | TypeText | KeyPress
    | Hotkey | HoldKey | ClipboardPaste | SemanticAction | SetText | SetValue | Increment,
    Field(discriminator="action"),
]
