"""Write the models in the ONNX format for the demo page, which runs them in the browser.

Run: python -m listing_assistant.export_demo
"""

import json
import math
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxscript import FLOAT, UINT8, script
from onnxscript import opset18 as op
from torch import nn

from listing_assistant.assistant import Assistant
from listing_assistant.image_model import SIZE

MODELS = Path("models")
OUT = Path("demo/models")


@script(default_opset=op)
def prepare(photo: UINT8[None, None, 4]) -> FLOAT[1, 3, SIZE, SIZE]:
    """The steps of square() and to_tensor(), for a photo as height, width, and 4 colour values.

    As a part of the model file, these steps cannot be different in the browser. ONNX Runtime
    resizes like Pillow if antialias=1, exclude_outside=1 and cubic_coeff_a=-0.5.
    """
    old = op.Cast(op.Shape(photo, end=2), to=TensorProto.DOUBLE)
    new = op.Round(old / op.ReduceMax(old) * 224.0)
    before = op.Cast(op.Round((224.0 - new) / 2.0), to=TensorProto.INT64)
    new = op.Cast(new, to=TensorProto.INT64)
    colours = op.Unsqueeze(op.Transpose(photo[:, :, :3], perm=[2, 0, 1]), [0])
    small = op.Resize(
        colours,
        None,
        None,
        op.Concat([1, 3], new, axis=0),
        mode="cubic",
        antialias=1,
        exclude_outside=1,
        cubic_coeff_a=-0.5,
    )
    white = op.Cast(255, to=TensorProto.UINT8)
    pads = op.Concat([0, 0], before, [0, 0], 224 - new - before, axis=0)
    square = op.Cast(op.Pad(small, pads, white), to=TensorProto.FLOAT) / 255.0
    mean = op.Constant(value=helper.make_tensor("mean", 1, [3, 1, 1], [0.485, 0.456, 0.406]))
    std = op.Constant(value=helper.make_tensor("std", 1, [3, 1, 1], [0.229, 0.224, 0.225]))
    return (square - mean) / std


class NextWord(nn.Module):
    """The title model, but only with the scores of the next word."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, words: torch.Tensor, category: torch.Tensor) -> torch.Tensor:
        return self.model(words, category)[0, -1]


def to_onnx(network: nn.Module, inputs: dict, output: str, **options) -> onnx.ModelProto:
    program = torch.onnx.export(
        network.eval(),
        tuple(inputs.values()),
        input_names=list(inputs),
        output_names=[output],
        opset_version=op.version,
        dynamo=True,
        verbose=False,
        **options,
    )
    return program.model_proto


def remove_notes(model: onnx.ModelProto) -> None:
    """The export adds notes with folder names of this computer. A public file must not have them."""
    for part in [*model.graph.node, *model.graph.value_info]:
        part.ClearField("metadata_props")


def store_in_16_bits(model: onnx.ModelProto) -> None:
    """Halve the download. The browser changes the weights back to 32 bits when it loads them."""
    for weight in model.graph.initializer:
        if weight.data_type == TensorProto.FLOAT and math.prod(weight.dims) > 1000:
            values = numpy_helper.to_array(weight).astype(np.float16)
            name = weight.name
            weight.CopyFrom(numpy_helper.from_array(values, f"{name}_16"))
            cast = helper.make_node("Cast", [weight.name], [name], to=TensorProto.FLOAT)
            model.graph.node.insert(0, cast)


def export(assistant: Assistant, out: Path) -> None:
    photo = assistant.photo_models["B"]
    out.mkdir(parents=True, exist_ok=True)

    pixels = torch.zeros(1, 3, SIZE, SIZE)
    network = to_onnx(nn.Sequential(photo.network, nn.Softmax(1)), {"pixels": pixels}, "confidence")
    first = prepare.to_model_proto(ir_version=network.ir_version)
    first = onnx.compose.add_prefix(first, "prepare_", rename_inputs=False)
    names = [(first.graph.output[0].name, "pixels")]
    photo_model = onnx.compose.merge_models(first, network, io_map=names)

    inputs = {
        "words": torch.zeros(1, 5, dtype=torch.int32),
        "category": torch.zeros(1, dtype=torch.int32),
    }
    shapes = {"words": {1: torch.export.Dim.DYNAMIC}, "category": None}
    title_model = to_onnx(NextWord(assistant.title_model), inputs, "scores", dynamic_shapes=shapes)

    for name, model in [("photo", photo_model), ("title", title_model)]:
        remove_notes(model)
        store_in_16_bits(model)
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, out / f"{name}.onnx")
    words = assistant.vocabulary.words
    page_data = {
        "limit": photo.limit,
        "photo_categories": photo.categories,
        "title_categories": assistant.title_categories,
        "words": words,
        "display": [assistant.vocabulary.display.get(word, "") for word in words],
    }
    (out / "words.json").write_text(json.dumps(page_data, ensure_ascii=False))


if __name__ == "__main__":
    export(Assistant(MODELS), OUT)
