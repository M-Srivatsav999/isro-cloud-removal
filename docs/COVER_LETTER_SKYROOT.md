# Cover Letter — Skyroot Aerospace (Software / AI / Mission Systems Internship)

**Applicant:** M. Srivatsav  
**Education:** B.Tech Computer Science and Engineering (4th Year), Sphoorthy Engineering College, Hyderabad  
**GitHub:** [github.com/M-Srivatsav999/isro-cloud-removal](https://github.com/M-Srivatsav999/isro-cloud-removal)

---

Dear Skyroot Aerospace Hiring Team,

I am writing to apply for an internship at Skyroot Aerospace. As a final-year Computer Science & Engineering student passionate about space technology and high-reliability software systems, I recently built an end-to-end **Generative AI Cloud Removal System** designed around ISRO's LISS-IV multispectral satellite imagery.

Working on this project as a solo engineer without local GPU hardware taught me how to design efficient, testable, production-ready pipelines under real resource constraints:

- **Systems & Memory Engineering:** Resolved out-of-memory failures in large multispectral dataset creation by engineering a streaming, chunked HDF5 writer (`IncrementalHDF5Writer`) with leak-free scene-grouped splitting, reducing peak memory overhead from >6 GB to <300 MB.
- **Full-Stack ML Deployment:** Built a modular PyTorch architecture (Baseline U-Net + Hybrid ASPP/Self-Attention/Cross-Attention + PatchGAN option), checkpoint auto-matching factory, ONNX Runtime CPU inference runner, FastAPI REST backend with GeoTIFF CRS preservation, Streamlit Mission Control interface, Docker containerization, and GitHub Actions CI with an automated `pytest` suite.
- **Verification & Honest Telemetry:** Added MC Dropout epistemic uncertainty estimation, GradCAM attribution, Sobel edge preservation, and strict separation between ground-truth benchmarks and reference-free diagnostics—ensuring downstream consumers never mistake unverified outputs for validated telemetry.

I am eager to bring this ownership mindset—taking complex technical problems from first principles through testing and deployment—to Skyroot Aerospace's engineering teams. Thank you for considering my application.

Sincerely,  
**M. Srivatsav**
