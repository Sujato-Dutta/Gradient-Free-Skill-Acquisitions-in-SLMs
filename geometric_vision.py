"""Fixed spatial filter, modulus, and recognition operations in stock Pythia MLPs."""

import math

from inference import torch

from autonomous_vision import Autonomous
from fixed_capacity import gate_install, host_trace
from visual_pilot import frequency_rows


def localized_filters():
    rows = []
    area = torch.arange(4, dtype=torch.float64) - 1.5
    dx = area[None].expand(4, -1)
    dy = dx.T
    kernels = (dx, dy, dx + dy, dx - dy)
    for start_y in (0, 4):
        for start_x in (0, 4):
            for kernel in kernels:
                array = torch.zeros((8, 8), dtype=torch.float64)
                array[start_y:start_y + 4, start_x:start_x + 4] = kernel / kernel.norm()
                rows.append(array.flatten())
    return torch.stack(rows)


class GeometricVision(Autonomous):
    def __init__(self, exp, basis):
        super().__init__(exp, basis)
        one = torch.ones((128, 1), dtype=basis.dtype) / math.sqrt(128)
        full, _, _ = torch.linalg.svd(torch.cat((one, basis, self.pixels), dim=1), full_matrices=True)
        self.edge_wires = full[:, 76:92]
        self.haar = localized_filters()
        self.literal = frequency_rows(23)
        self.sigma = 96 * math.sqrt((1 + 0.65 ** 2) / 128)
        self.lexical = self.lexical_directions()

    def programs(self, gallery, labels, spec):
        strength, cutoff, readout = (spec[name] for name in ("strength", "cutoff", "gain"))
        early = None
        filters = self.haar @ self.pixels.T
        gain = 4.0
        if strength > 0:
            reads = torch.cat((filters, -filters), dim=0)
            writes = torch.cat((self.edge_wires, self.edge_wires), dim=1).T * gain
            early = {"rows": reads, "thresholds": torch.zeros(len(reads), dtype=torch.float64), "writes": writes, "marker": self.mode}
        extract_raw = self.literal @ self.pixels.T
        names = gallery.double() @ self.literal.T
        if strength > 0:
            feature = (gallery.double() @ self.haar.T).abs()
            names = torch.cat((names, strength * feature), dim=1)
            extract = torch.cat((extract_raw, strength * (self.sigma / gain) * self.edge_wires.T), dim=0)
        else:
            extract = extract_raw
        memory = names / names.norm(dim=1, keepdim=True).clamp_min(1e-10)
        rows = memory @ extract
        writes = self.lexical[:, labels].T * readout
        return early, {"rows": rows, "thresholds": torch.full((len(rows),), -cutoff, dtype=rows.dtype),
                       "writes": writes, "marker": self.mode, "sharpness": 16}

    @torch.inference_mode()
    def install_geometry(self, gallery, labels, host, spec, *, occupied=None):
        occupied = occupied or {}
        early_code, late_code = self.programs(gallery, labels, spec)
        early = None if early_code is None else gate_install(
            self.exp, 4, **early_code, host=host_trace(self.exp, host, 4), method=spec["method"],
            forbidden=occupied.get(4, []), compensate=spec.get("compensate", True),
        )
        late = gate_install(self.exp, 5, **late_code, host=host_trace(self.exp, host, 5), method=spec["method"],
                            forbidden=occupied.get(5, []), compensate=spec.get("compensate", True))
        return {"4": early, "5": late}


def shift(images, dy, dx):
    source = images.reshape(-1, 8, 8)
    output = torch.zeros_like(source)
    y = slice(max(dy, 0), 8 + min(dy, 0))
    x = slice(max(dx, 0), 8 + min(dx, 0))
    output[:, y, x] = source[:, slice(max(-dy, 0), 8 + min(-dy, 0)), slice(max(-dx, 0), 8 + min(-dx, 0))]
    return output.flatten(1)
