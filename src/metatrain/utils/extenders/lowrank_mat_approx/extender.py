from typing import Any, Optional

import torch
from metatensor.torch import Labels, TensorMap
from metatomic.torch import ModelOutput, NeighborListOptions, System

from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.matrix_helpers import get_atomic_basis
from metatrain.utils.data.target_info import get_generic_target_info
from metatrain.utils.data.matrix_helpers import blocks_to_matrix

from ..abc import ExtenderInterface
from .documentation import Hypers


class LowrankMatApprox(ExtenderInterface[Hypers]):
    """
    Passes the inputs to the outputs without any modification.

    :param hypers: A dictionary with the extender's hyper-parameters.
    :param dataset_info: Information containing details about the dataset, such as
        target quantities and atomic types.
    """

    __checkpoint_version__ = 1

    def __init__(self, hypers: Hypers, dataset_info: DatasetInfo):
        super().__init__(hypers, dataset_info)

        # Get the information about the output targets from the dataset info
        out_names = hypers["outputs"]
        if isinstance(out_names, str):
            out_names = [out_names]
        if out_names is None:
            raise ValueError("LowrankMatApprox extender requires at least one output target")

        input_name = hypers["contraction"]
        
        # Build the target infos that the extender will request.
        self.out_targets = {}
        self._input_target_infos = {}
        operations = []
        targets = dataset_info.targets
        for out_name in out_names:
            nodes_name = f"mtt::matrix_nodes::{out_name}"
            edges_name = f"mtt::matrix_edges::{out_name}"

            nodes_target = targets[nodes_name]
            edges_target = targets[edges_name]

            self.out_targets[nodes_name] = nodes_target
            self.out_targets[edges_name] = edges_target

            self._input_target_infos[nodes_name] = nodes_target
            self._input_target_infos[edges_name] = edges_target

            primitive_basis, _ = get_atomic_basis([nodes_target.layout, edges_target.layout])

            irreps_counts = {k: {} for k in primitive_basis}
            for k in primitive_basis:
                for l, _ in primitive_basis[k]:
                    if l not in irreps_counts[k]:
                        irreps_counts[k][l] = 0
                    irreps_counts[k][l] += 1
            irreps = {k: [
                {"o3_lambda": l, "o3_sigma": 1, "count": counts[l]} for l in sorted(counts.keys())
            ] for k, counts in irreps_counts.items()}

            contracted_irreps = self.hypers["contracted_basis"]
            contraction_matrix_irreps = {
                k: [irreps[k], contracted_irreps[k]]
            }

            self.primitive_basis = primitive_basis
            self.contracted_basis = {k: [] for k in contracted_irreps}
            for k, irreps in contracted_irreps.items():
                for irrep in irreps:
                    l = irrep["o3_lambda"]
                    for n in range(irrep["num"]):
                        self.contracted_basis[k].append((l, n))

            inp_nodes = get_generic_target_info(
                input_name,
                dict(
                    quantity="",
                    unit="",
                    num_subtargets=1,
                    sample_kind="atom",
                    type=dict(
                        spherical=dict(
                            product="coupled",
                            irreps=contraction_matrix_irreps
                        )
                    )

                )
            )
            inp_edges = get_generic_target_info(
                input_name,
                dict(
                    quantity="",
                    unit="",
                    num_subtargets=1,
                    sample_kind="atom_pair",
                    type=dict(
                        spherical=dict(
                            product="coupled",
                            irreps=contraction_matrix_irreps
                        )
                    )
                )
            )

            self._input_target_infos[f"mtt::matrix_nodes::{input_name}"] = inp_nodes
            self._input_target_infos[f"mtt::matrix_edges::{input_name}"] = inp_edges

        self.operations = torch.nn.ModuleList(operations)

    def requested_extender_inputs(
        self, outputs: Optional[dict[str, ModelOutput]] = None
    ) -> dict[str, TargetInfo]:
        if outputs is None:
            return self._input_target_infos

        return self._input_target_infos

    def requested_neighbor_lists(
        self,
    ) -> list[NeighborListOptions]:
        return []

    def supported_outputs(self) -> dict[str, TargetInfo]:
        """
        Returns the supported outputs for the extender.

        :return: A dictionary containing the supported outputs
          for the extender.
        """
        return self.out_targets

    def forward(
        self,
        systems: list[System],
        outputs: dict[str, ModelOutput],
        inputs: dict[str, TensorMap],
        selected_atoms: Optional[Labels] = None,
    ) -> dict[str, TensorMap]:

        if selected_atoms is not None:
            raise NotImplementedError("LowrankMatApprox extender does not support selected_atoms")

        system_ids = inputs["mtt::aux::system_index"].block().values.ravel().to(torch.int64)

        Ms = blocks_to_matrix(
            [inputs[out_name] for out_name in self.out_targets],
            systems,
            self.primitive_basis,
            system_ids=system_ids
        )
        Cs = blocks_to_matrix(
            [inputs[f"mtt::matrix_nodes::{self.hypers['contraction']}"], inputs[f"mtt::matrix_edges::{self.hypers['contraction']}"]],
            systems,
            [self.primitive_basis, self.contracted_basis],
            system_ids=system_ids
        )

        Ss = blocks_to_matrix(
            [inputs[out_name.replace(self.hypers['contraction'], "overlap")] for out_name in self.out_targets],
            systems,
            self.primitive_basis,
            system_ids=system_ids
        )

        loss = torch.zeros((), dtype=torch.float, device=predictions[node_target].device)
        # Loop over matrices
        for i, ((C_shifts, C), (target_shifts, M), (overlap_shifts, overlap)) in enumerate(zip(Cs, Ms, Ss)):

            # Get the first supercell (0,0,0)
            C = C[0]
            M = M[0]
            S = overlap[0]

            # Compute roundtrip transformation (contract and uncontract)
            contracted_S = C.T @ S @ C
            reconstructed_M = C @ torch.linalg.inv(contracted_S) @ C.T @ S @ M

            # Now convert M to blocks.


        return loss


    def get_checkpoint(self, best_state_dict: Optional[dict[str, Any]] = None) -> dict:
        """
        Get the checkpoint of the extender.

        :return: A dictionary containing the state of the extender.
        """
        state_dict = self.state_dict()
        return {
            "extender_name": "graph2mat",
            "extender_ckpt_version": self.__checkpoint_version__,
            "extender_data": {
                "hypers": self.hypers,
                "dataset_info": self.dataset_info,
            },
            "model_state_dict": state_dict,
            "best_model_state_dict": best_state_dict,
        }

    @classmethod
    def load_checkpoint(
        cls, checkpoint: dict[str, Any], context: str
    ) -> "Graph2MatHook":
        """
        Load the checkpoint of the extender.

        :param checkpoint: A dictionary containing the state of the extender.
        """
        if checkpoint["extender_ckpt_version"] != cls.__checkpoint_version__:
            raise ValueError(
                f"Invalid checkpoint version for the extender: "
                f"expected {cls.__checkpoint_version__}, got "
                f"{checkpoint['extender_ckpt_version']}"
            )

        extender = cls(
            hypers=checkpoint["extender_data"]["hypers"],
            dataset_info=checkpoint["extender_data"]["dataset_info"],
        )

        if context in ("export", "finetune"):
            model_state_dict = checkpoint["best_model_state_dict"] or checkpoint["model_state_dict"]
        else:
            model_state_dict = checkpoint["model_state_dict"]

        extender.load_state_dict(model_state_dict)
        return extender
