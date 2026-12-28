# Lonestar6 launch receipt

Submitted on 26 December 2026 under IRI23021 in the `vm-small` partition. Each task runs with two CPU threads and one PyTorch inter-op thread. The E5 jobs score both datasets sequentially within each bank.

| Stage | Slurm job | Tasks | Dependency |
| --- | ---: | ---: | --- |
| E1 bottleneck diagnosis | 3714985 | 4 | None |
| E2 BabyLlama multi-head screen | 3714988 | 2 | Successful E1 completion |
| E3 relevance accessibility | 3714986 | 5 | None |
| E5 mixed contexts | 3714987 | 5 | None |

E4 remains conditional on the registered E3 accessibility gate. Other architectures remain conditional on the BabyLlama replication decision. This launch uses CPU resources only.

The authorized archive is `slurm_inputs_62621_portable.tar.gz` with SHA-256
`7e0cc3519b64577bc131868c523239a7f983a7e7e97d790ae18847e696e0d73c`.
All 112 staged member checksums matched on Lonestar6. The campaign root on the cluster is
`/scratch/11617/sujato_ts/wsp-vision-retrieval-20261224/fast/enhancements/communication_extension_62621_r2`.
It contains `jobs.tsv`, Slurm logs under `logs/`, and experiment output under
`enhancements/communication_extension/records/`.

The earlier E1 and E3 attempts, 3714972 and 3714975, stopped before model
execution because two frozen source paths were encoded with a Windows drive
prefix. The retained r2 archive uses portable workspace-relative members and
resolves the original manifest entries without altering the manifests. The
original E5 array exceeded the scheduler submission limit. The submitted E5
layout uses five bank tasks for the ten bank and dataset combinations.
