# Cover Letter — ISRO (SAC / NRSC / RESPOND Internship Application)

**Applicant:** M. Srivatsav  
**Education:** B.Tech Computer Science and Engineering (4th Year), Sphoorthy Engineering College, Hyderabad  
**GitHub:** [github.com/M-Srivatsav999/isro-cloud-removal](https://github.com/M-Srivatsav999/isro-cloud-removal)

---

Dear Hiring / Research Mentoring Team,

I am writing to apply for an internship / project trainee opportunity with the Indian Space Research Organisation (ISRO). Motivated by ISRO's generative AI cloud removal problem statement for Resourcesat-2/2A **LISS-IV** imagery (5.8 m resolution, Green/Red/NIR, 10-bit), I independently engineered an end-to-end cloud detection, terrain reconstruction, and geospatial serving system built around Indian remote-sensing requirements.

Through this project, I focused on solving real operational challenges rather than building a notebook prototype alone:

- **Sensor-Aligned Geospatial Engineering:** Implemented GeoTIFF I/O, automatic UTM reprojection, 10-bit LISS-IV and Sentinel-2 (`B03/B04/B08`) band normalization, and overlapping **Hann-feathered tiled inference** so large satellite scenes can be reconstructed without grid seams while preserving `CRS` and affine transform metadata.
- **Physics & Deep Learning Hybrid Modeling:** Built a `CloudMaskUNet` (0.9988 IoU on synthetic validation) combined with NDVI/brightness/achromaticity priors, alongside a Baseline U-Net (27.84 dB synthetic validation PSNR) and a multi-scale Hybrid architecture integrating ASPP, bottleneck 2D self-attention, CBAM decoding, optional Sentinel-1 SAR cross-attention, and a masked spectral refinement head that matches reconstructed cloud regions strictly to unoccluded clear-pixel statistics.
- **Numerical Stability & Engineering Rigor:** Diagnosed and eliminated `acos` gradient singularities in Spectral Angle Mapper (SAM) optimization, built a streaming chunked HDF5 dataset pipeline to eliminate OOM crashes on constrained GPUs, integrated MC Dropout uncertainty and GradCAM explainability, and packaged the entire workflow with FastAPI, Streamlit, ONNX export, Docker, and an automated `pytest` suite.

Equally important, my repository documents exact measured metrics separately from pending real-imagery benchmarks on EuroSAT and SEN12MS-CR—reflecting a commitment to scientific honesty and reproducible verification.

I would welcome the opportunity to contribute my PyTorch, geospatial data engineering, and software systems skills to ongoing Earth observation and payload data-processing work at SAC / NRSC. Thank you for your time and consideration.

Sincerely,  
**M. Srivatsav**
