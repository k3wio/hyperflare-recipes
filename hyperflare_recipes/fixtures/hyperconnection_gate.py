# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Private activations and output storage for complete stream-gating trials."""

import torch
from b12x.preparation import PreparedCall


class HyperconnectionGateInputs:
    def __init__(self, source, normalized, output, workspace, *, emit_mxfp8: bool = False):
        self.source = torch.empty_like(source)
        self.normalized = torch.empty_like(normalized)
        self.output = torch.empty_like(output)
        self.workspace = torch.empty_like(workspace)
        self.emit_mxfp8 = bool(emit_mxfp8)
        if self.emit_mxfp8:
            rows, hidden = output.shape
            self.a_values = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=source.device)
            self.a_scales = torch.empty((rows, hidden // 32), dtype=torch.uint8, device=source.device)
        else:
            self.a_values = self.a_scales = None
        generator = torch.Generator(device=source.device).manual_seed(3187)
        self.seeds = tuple(torch.randn(t.shape, dtype=t.dtype, device=t.device,
                                      generator=generator) * .125
                           for t in (source, normalized))
        tensors = (self.source, self.normalized, self.output, self.workspace, *self.seeds)
        if self.emit_mxfp8:
            tensors = (*tensors, self.a_values, self.a_scales)
        self.nbytes = sum(t.nbytes for t in tensors)

    def produce(self):
        self.source.copy_(self.seeds[0])
        self.normalized.copy_(self.seeds[1])

    def call(self, state, weight):
        if self.emit_mxfp8:
            return PreparedCall(
                run=lambda: state.run_mxfp8(
                    self.source, weight, self.normalized, self.output,
                    self.a_values, self.a_scales, self.workspace,
                ),
                produce=self.produce, output=self.output, owners=(self, weight),
            )
        return PreparedCall(
            run=lambda: state.run(self.source, weight, self.normalized, self.output, self.workspace),
            produce=self.produce, output=self.output, owners=(self, weight),
        )
