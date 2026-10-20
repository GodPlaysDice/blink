# Primary research links and optional extension references

**Professor Kaoutar El Maghraoui**

- SparseST: https://arxiv.org/abs/2511.14753 — spatiotemporal sparsity, not identical to our detector scheduler.
- Multiobjective hardware-aware NAS: https://research.ibm.com/publications/multi-objective-hardware-aware-neural-architecture-search-with-pareto-rank-preserving-surrogate-models — constrained hardware cost/quality reasoning.
- Mixed-precision mapping: https://www.nature.com/articles/s41467-026-71071-1 — extension *only* if profiles justify.

**Closest prior work; prevents overclaiming novelty**

- Detect or Track (AAAI 2019): https://ojs.aaai.org/index.php/AAAI/article/view/4906
- CaTDet (MLSys 2019): https://proceedings.mlsys.org/paper_files/paper/2019/hash/146b291bfc50fb43464b8ef8b1fea5f0-Abstract.html
- Reducto (SIGCOMM 2020): https://doi.org/10.1145/3387514.3405874
- Chameleon (SIGCOMM 2018): https://doi.org/10.1145/3230543.3230574
- Deep Feature Flow (CVPR 2017): https://openaccess.thecvf.com/content_cvpr_2017/html/Zhu_Deep_Feature_Flow_CVPR_2017_paper.html
- Towards Streaming Perception (ECCV 2020): https://arxiv.org/abs/2005.10420
- A Delay Metric for Video Object Detection (ICCV 2019): https://openaccess.thecvf.com/content_ICCV_2019/html/Mao_A_Delay_Metric_for_Video_Object_Detection_What_Average_Precision_ICCV_2019_paper.html
- Detection and Tracking Meet Drones Challenge (TPAMI): https://doi.org/10.1109/TPAMI.2021.3119563

**Tools**

- VisDrone VID: https://github.com/VisDrone/VisDrone-Dataset
- VID official scoring: https://github.com/VisDrone/VisDrone2018-VID-toolkit
- PyTorch/torchvision: https://pytorch.org/get-started/locally/
- PyTorch Profiler: https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- NVIDIA Nsight Systems: https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- ByteTrack: https://github.com/FoundationVision/ByteTrack

**Simulators, OPTIONAL after core held-out GPU evaluation**

- Webots (first practical candidate): https://github.com/cyberbotics/webots
- Project AirSim (Unreal renderer required for RGB): https://github.com/iamaisim/ProjectAirSim
- Flightmare: https://github.com/uzh-rpg/flightmare
- gym-pybullet-drones (control reference rather than automatic RGB validation): https://github.com/utiasDSL/gym-pybullet-drones

Simulation results must have known camera frames, object GT and the same inference scheduler/evaluator. Showing a rendered demo is **not** equivalent to a controlled benchmark.
