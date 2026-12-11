"""Little helper script to evaluate the model from a ckpt file while
it is not torchscript compatible yet."""

from typing import Optional, Union

import ase
import sisl
import torch
from metatomic.torch import ModelOutput, systems_to_torch

from metatrain.utils.data import CollateFn, Dataset, unpack_batch
from metatrain.utils.neighbor_lists import (
    get_requested_neighbor_lists,
    get_system_with_neighbor_lists_transform,
)
from metatrain.utils.transfer import batch_to
from metatrain.utils.io import model_from_checkpoint
from metatrain.utils.data.matrix_helpers import get_atomic_basis, blocks_to_matrix


class Graph2MatCalculator:
    def __init__(self, model_ckpt):
        ckpt = torch.load(model_ckpt, map_location="cpu")
        self.model = model_from_checkpoint(ckpt, context="export").to(
            torch.float64
        )
        self.requested_neighbor_lists = get_requested_neighbor_lists(
            self.model
        )

        dataset_keys = self.model.dataset_info.targets.keys()
        matrices = [k.split("::")[-1] for k in dataset_keys if "::matrix_nodes::" in k]
        
        self.atomic_basis = {
            k: get_atomic_basis(
                [
                    self.model.dataset_info.targets[f"mtt::matrix_nodes::{k}"].layout,
                    self.model.dataset_info.targets[f"mtt::matrix_edges::{k}"].layout,
                ]
            ) for k in matrices
        }

    def __call__(
        self,
        atoms: Union[ase.Atoms, list[ase.Atoms]],
        properties: Optional[list[str]] = None,
        out_format: Optional[str] = None,
        gradients: bool = False,
    ) -> dict[str, torch.Tensor]:

        self.model = self.model.to(torch.float32)
        self.model.eval()

        if properties is None:
            properties = list(self.atomic_basis)

        targets = {}
        for matrix_name in properties:
            targets[f"mtt::matrix_nodes::{matrix_name}"] = ModelOutput(sample_kind="atom")
            targets[f"mtt::matrix_edges::{matrix_name}"] = ModelOutput(sample_kind="atom_pair")

        collate_fn = CollateFn(
            list(targets),
            callables=[
                get_system_with_neighbor_lists_transform(self.requested_neighbor_lists),
            ],
        )

        single_atoms = False
        if isinstance(atoms, ase.Atoms):
            single_atoms = True
            atoms = [atoms]
        
        systems = systems_to_torch(atoms)

        systems = [
            system.to(torch.float64) for system in systems
        ]  # so that they can be pickled
        dataset = Dataset.from_dict({"system": systems})
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, collate_fn=collate_fn, shuffle=False
        )

        batch = next(iter(dataloader))
        systems, batch_targets, batch_extra_data = unpack_batch(batch)
        systems, batch_targets, batch_extra_data = batch_to(
            systems, batch_targets, batch_extra_data, dtype=torch.float32, device="cpu"
        )

        for system in systems:
            system.positions.requires_grad_(gradients)

        out = self.model(systems, outputs=targets)

        out = self._convert_output(systems, out, out_format=out_format)

        if single_atoms:
            out = {k: v[0] for k, v in out.items()}
        
        return out

    def _convert_output(self, systems, out, out_format):

        results = {}

        for k in out.keys():
            if k.startswith("mtt::matrix_nodes::"):
                matrix_name = k.split("::")[-1]
                node_target = f"mtt::matrix_nodes::{matrix_name}"
                edge_target = f"mtt::matrix_edges::{matrix_name}"

                matrices = blocks_to_matrix(
                    [out[node_target], out[edge_target]],
                    systems,
                    self.atomic_basis[matrix_name],
                )

                # matrices = [
                #     torch.concatenate([*ms], dim=-1) for (shifts, ms) in matrices
                # ]

                matrices = [
                    torch.concatenate([*ms], dim=0) for (shifts, ms) in matrices
                ]

                if out_format == "numpy":
                    matrices = [m.detach().cpu().numpy() for m in matrices]

                results[matrix_name] = matrices

        results["systems"] = systems
            
        return results

    def convert_sample(self, sample, out_format: Optional[str]):
        system = sample["system"]
        target_names = [
            field
            for field in sample._fields
            if field not in ["system", "mtt::aux::system_index"]
        ]
        targets = {target_name: sample[target_name] for target_name in target_names}

        return self._convert_output([system], targets, out_format=out_format)
