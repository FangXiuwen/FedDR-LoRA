# Decoupled Low-Rank Adaptation for Robust Federated Fine-Tuning

This repository provides the official implementation of the following paper:

> **Decoupled Low-Rank Adaptation for Robust Federated Fine-Tuning**
>
> Xiuwen Fang\*, Xuliang Yang\*, Mang Ye
>
> *ICML 2026*

FedDR-LoRA (Federated Decoupled Robust LoRA) is a robust federated fine-tuning framework for
noisy-label scenarios. Each client keeps a shared down-projection matrix A together with a clean
up-projection B<sup>c</sup> and a noisy up-projection B<sup>n</sup>. Local fine-tuning consists of
**Dual-Branch LoRA Warm-up**, **Decoupled LoRA Fine-Tuning** and **Noisy Branch Negative
Learning**; the server aggregates B<sup>c</sup> and B<sup>n</sup> separately while A stays local
(**Asymmetric Global Aggregation**).

## Project Structure

```
FedDR-LoRA/
├── Dataset/
│   ├── cifar.py            # CIFAR-10/100 with pairflip / symflip label noise injection
│   ├── init_dataset.py     # Per-client dataset wrappers
│   ├── sampling.py         # IID and Dirichlet non-IID partitioning
│   └── utils.py            # Dataloaders (incl. the indexed dataloader), partitioning, logging
├── HHF/
│   └── FDLoRA.py           # Main entry: federated training loop of FedDR-LoRA
└── Network/
    └── Models_Def/
        └── lora_fxw.py     # Dual-branch LoRA injection into a timm Vision Transformer
```

Correspondence between the paper and the code:

| Paper | Code |
| --- | --- |
| Shared A, clean branch {A, B<sup>c</sup>}, noisy branch {A, B<sup>n</sup>} (Sec. 3.1) | `lora_fxw.py`: `linear_a_q/v` (A), `linear_b_q/v` + `head2` (clean), `noisy_linea_b_q/v` + `head1` (noisy) |
| Dual-Branch LoRA Warm-up (Sec. 3.2) | `update_model_via_private_data_stage1`, `train_noisy_branch` |
| Decoupled LoRA Fine-Tuning (Sec. 3.3) | `update_model_via_private_data_stage2` |
| Noisy Branch Negative Learning (Sec. 3.4) | `generate_logit_adjusted_soft_labels`, `update_model_via_private_data_stage3`, `generalized_cross_entropy`, `negative_kl_divergence_loss` |
| Asymmetric Global Aggregation (Sec. 3.5) | aggregation block in the main loop of `FDLoRA.py` |

## Requirements

```bash
pip install torch torchvision timm numpy scipy matplotlib pandas seaborn tensorboardX einops safetensors six
```

A CUDA device is required.

## Dataset Setup

Place CIFAR-100 under `Dataset/cifar_100/`. The code downloads it automatically on the
first run, or you can extract it manually:

```
Dataset/
└── cifar_100/
    └── cifar-100-python/
        ├── train
        ├── test
        └── meta
```

## Pretrained ViT Setup

The backbone is ViT-B/16 created by `timm.create_model('vit_base_patch16_224', pretrained=True)`.
timm downloads the weights from the Hugging Face Hub on the first run. On machines without
Internet access, populate the Hugging Face cache beforehand and set `HF_HUB_OFFLINE=1`.

## Usage

Before running, adjust the following lines of `HHF/FDLoRA.py` to your machine:

- line 6, `os.environ["CUDA_VISIBLE_DEVICES"] = "0"`: the GPU to use;
- line 117, `pretrain_model_dir`: where the stage checkpoints are saved (see below);
- `GPUMemoryReserver` keeps GPU memory reserved outside of training: 18,000 MB during soft-label
  generation (`memory_reserver.reserve(18000)`) and 7,000 MB during evaluation
  (`RESERVED_MEMORY_MB`). Lower these values on GPUs with less memory.

Then run

```bash
cd HHF
python FDLoRA.py
```

The script saves the client models after the warm-up stage (round 10) and after decoupled
fine-tuning (round 20) to `pretrain_model_dir/stage1` and `pretrain_model_dir/stage2`. On start,
it resumes from `stage2` (round 21) or `stage1` (round 11) if these checkpoints exist, so remove
them, or point `pretrain_model_dir` elsewhere, to train from scratch.

Logs are written to `Logs/FDLoRA.log`. Client checkpoints and per-round CSVs are written to
`Model_Storage/<dataset>_<partition><beta>_<noise_type><noise_rate>/lora_fedavg_childtuning_try1/`.

Each round evaluates the client models twice: before aggregation (stored in
`test_accuracy.csv`) and after aggregation (logged after `Final Evaluate Models`). The accuracy
reported in the paper is the average accuracy after aggregation in the last round.

## Configuration

All settings live at the top of `HHF/FDLoRA.py`. The defaults follow Sec. 4.1 and
Appendix C.2 of the paper:

| Setting | Variable | Value |
| --- | --- | --- |
| Clients | `N_Participants` | 10 |
| Communication rounds | `CommunicationEpoch` | 40 (warm-up 1–10, decoupled fine-tuning 11–20, negative learning 21–40) |
| Local epochs per round | — | 1 |
| Batch size | `TrainBatchSize` | 128 |
| Optimizer | `Pariticpant_Params` | SGD, lr 0.01, momentum 0.9, weight decay 1e-4 |
| LoRA rank / scaling | `LoRA_ViT_timm(r=4, alpha=4)` | 4 / 4 |
| Non-IID Dirichlet | `Noniid_Dirichlet_Beta` | 0.5 |
| Warm-up loss quantiles δ<sub>low</sub> / δ<sub>high</sub> | `rate_schedule` / `forget_rate=0.9` | 100th → 10th percentile / 90th percentile |
| EMA coefficient λ | `EmaAlpha` | 0.8 |
| GCE parameter | `GceQ` | 0.9 |
| Temperature τ | `Neg_Learn_Temp` | 0.9 |
| Negative learning weight η | `Lambda_NegLearn` | 0.01 (pairflip), 0.3 (symmetric) |

Label noise is controlled by `Noise_type` (`'pairflip'` / `'symmetric'`) and `Noise_rate`.
The paper reports noise rates of 0.2 and 0.4.

## Citation

```bibtex
@inproceedings{fang2026feddrlora,
  title={Decoupled Low-Rank Adaptation for Robust Federated Fine-Tuning},
  author={Fang, Xiuwen and Yang, Xuliang and Ye, Mang},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning},
  series={Proceedings of Machine Learning Research},
  volume={306},
  year={2026}
}
```
