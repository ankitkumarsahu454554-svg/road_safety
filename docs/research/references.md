# References (Verified December 2026)

Every factual claim, statistic, engineering code, model license, and dataset property referenced in CrossingRisk AI documentation is tied to a verified primary source below.

## 1. Government Reports & Official Indian Standards

1. **Ministry of Road Transport and Highways (MoRTH), Government of India (2023/2024).** *Road Accidents in India – 2022.* Transport Research Wing, New Delhi.  
   - Key verified figures: 4,61,312 accidents, 1,68,491 deaths, 4,43,366 injuries; over-speeding 71.2% of fatalities; two-wheelers ~44.5%, pedestrians ~19.5%.  
   - URL: https://morth.gov.in/ (Report summaries also referenced via https://savelifefoundation.org/)
2. **Ministry of Road Transport and Highways (MoRTH), Government of India (2024/2025).** *Road Accidents in India – 2023.* Transport Research Wing, New Delhi.  
   - Key verified figures: 4,80,583 accidents, 1,72,890 deaths, 4,62,825 injuries; two-wheelers 44.8% of fatalities; pedestrians ~20.4%; over-speeding 68.1%; rural areas 68.5% of fatalities; National Highways 63,112 deaths (~36%), State Highways 39,439 (~22.8%), Other Roads 70,339 (~40.7%).  
   - URL: https://morth.gov.in/
3. **MoRTH / Press Information Bureau (PIB).** Pedestrian safety circulars and highway infrastructure guidance (FOBs, subways, guard rails, raised crossings, bilingual signage).  
   - URL: https://pib.gov.in/
4. **Indian Roads Congress (IRC).** *IRC:103-2022: Guidelines for Pedestrian Facilities* (supersedes 2012, 1989). New Delhi: IRC.
5. **Indian Roads Congress (IRC).** *IRC:SP:88-2019: Manual on Road Safety Audit (First Revision).* New Delhi: IRC.
6. **Indian Roads Congress (IRC).** *IRC:99-2018: Guidelines for Traffic Calming Measures in Urban and Rural Areas (First Revision).* New Delhi: IRC.
7. **Indian Roads Congress (IRC).** *IRC:35: Code of Practice for Road Markings* (thermoplastic markings aligned with MoRTH Clause 803). New Delhi: IRC.
8. **Indian Roads Congress (IRC).** *IRC:67: Code of Practice for Road Signs.* New Delhi: IRC.

## 2. Peer-Reviewed Road Safety & Surrogate Safety Measures (SSM) Literature

9. **Hasain, N. M., & Ahmed, M. A. (2025).** Traffic safety evaluation using surrogate safety measures in the context of Indian mixed traffic: A critical review. *IATSS Research*, 49(2), 201–219.  
   - DOI: https://doi.org/10.1016/j.iatssr.2025.04.004
10. **Lamsal, S., Pradhananga, R., & Pandey, S. (2025).** Post encroachment time-based behavioral analysis of vehicle-pedestrian interactions at unsignalized midblock crosswalks. *Transportation Research Interdisciplinary Perspectives*, 34, 101681.  
    - DOI: https://doi.org/10.1016/j.trip.2025.101681
11. **Govinda, L., Raju, M. R. S., & Shankar, K. V. R. R. (2022).** Pedestrian-vehicle interaction severity level assessment at uncontrolled intersections using machine learning algorithms. *Safety Science*, 153, 105806.  
    - DOI: https://doi.org/10.1016/j.ssci.2022.105806
12. **Arun, A., Haque, M. M., Bhaskar, A., Washington, S., & Sayed, T. (2021).** A systematic mapping review of surrogate safety assessment using traffic conflict techniques. *Accident Analysis & Prevention*, 153, 106016.  
    - DOI: https://doi.org/10.1016/j.aap.2021.106016
13. **Chaudhari, A., Gore, N., Arkatkar, S., Joshi, G., & Pulugurtha, S. S. (2021).** Exploring pedestrian surrogate safety measures by road geometry at midblock crosswalks: A perspective under mixed traffic conditions. *IATSS Research*, 45(1), 87–101.  
    - DOI: https://doi.org/10.1016/j.iatssr.2020.06.001
14. **Laureshyn, A., Svensson, Å., & Hydén, C. (2010).** Evaluation of traffic safety, based on micro-level behavioural data: Theoretical framework and first implementation. *Accident Analysis & Prevention*, 42(6), 1637–1646.  
    - DOI: https://doi.org/10.1016/j.aap.2010.03.021
15. **Hydén, C. (1987).** *The Development of a Method for Traffic Safety Evaluation: The Swedish Traffic Conflicts Technique.* Bulletin No. 70, Department of Traffic Planning and Engineering, Lund Institute of Technology (Lund University), Sweden.

## 3. Computer Vision Models, Tracking Algorithms & Licenses

16. **Ge, Z., Liu, S., Wang, F., Li, Z., & Sun, J. (2021).** *YOLOX: Exceeding YOLO Series in 2021.* arXiv:2107.08430. License: **Apache-2.0**.  
    - Paper: https://arxiv.org/abs/2107.08430  
    - Code & ONNX Releases: https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0
17. **Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022).** *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022. License: **MIT**.  
    - Paper: https://arxiv.org/abs/2110.06864
18. **Cao, J., Pang, J., Weng, X., Khirodkar, R., & Kitani, K. (2023).** *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking (OC-SORT).* CVPR 2023. License: **MIT**.  
    - Repo: https://github.com/noahcao/OC_SORT
19. **PyTorch / Torchvision (`ssdlite320_mobilenet_v3_large` fallback).** License: **BSD-3-Clause**.  
    - URL: https://pytorch.org/vision/
20. **Ultralytics YOLO (Evaluated & NOT used in default runtime due to AGPL-3.0 copyleft).**  
    - URL: https://github.com/ultralytics/ultralytics

## 4. Public Traffic Datasets Audited

21. **Visaitech (2026).** *Visaitech Mixed-Traffic Vehicle Detection Dataset (v0.1).* Hugging Face. License: **CC BY 4.0**.  
    - URL: https://huggingface.co/datasets/visaitech/vehicle-mixed-traffic-detection  
    - Verified file count & content: 293 annotated frames (6 videos), 203 raw anonymized MP4 clips in `videos/`, 4 classes (`pedestrian`, `2-wheeler`, `3-wheeler`, `4-wheeler`).
22. **Sharma, A., Mhatre, C., Gawali, S., Bokkasam, R., Kishore, B., Pattanaik, V., Rambha, T., Pinjari, A. R., Kovvali, V., Chakraborty, A., Rathore, P., Krishnapuram, R., & Simmhan, Y. (2025).** *The Urban Vision Hackathon Dataset and Models (UVH-26-v1.0).* AIM@IISc & CiSTUP, Indian Institute of Science Bengaluru. arXiv:2511.02563. DOI: `10.48550/arXiv.2511.02563`. Dataset License: **CC BY 4.0**.  
    - Paper: https://arxiv.org/abs/2511.02563  
    - Dataset: https://huggingface.co/datasets/iisc-aim/UVH-26  
    - Models: https://huggingface.co/iisc-aim/UVH-26
23. **T-Sim Lab, IIT Roorkee.** *ITD: Indian Traffic Dataset (v1.2).* Fixed CCTV, 9 Indo-HCM classes, 25+ locations across 14 states.  
    - URL: https://github.com/tsim-iitr/ITD-Indian-traffic-dataset
24. **Varma, G., Subramanian, A., Namboodiri, A., Chandraker, M., & Jawahar, C. V. (IIIT Hyderabad).** *IDD: Indian Driving Dataset.* INSAAN Mobility Portal. Academic non-commercial registration.  
    - URL: https://idd.insaan.iiit.ac.in/
25. **DATS_2022.** Dense Autonomous Traffic Scenario / Dataset hosted on Mendeley Data (30 FPS short sequences, Indian urban/rural).  
    - URL: https://data.mendeley.com/
