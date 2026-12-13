import axios from "axios";

const api = axios.create({
  baseURL: "http://localhost:8000/api",
  timeout: 15000,
});

export const getHealth = () => api.get("/health").then((r) => r.data);
export const getModelInfo = () => api.get("/model-info").then((r) => r.data);
export const getPatients = () => api.get("/patients").then((r) => r.data);
export const getModelMetrics = () => api.get("/model-metrics").then((r) => r.data);

export const predictPatient = (patient_id, selected_modalities) =>
  api.post("/predict", { patient_id, selected_modalities }).then((r) => r.data);

export const comparePatient = (patient_id, configurations) =>
  api.post("/predict/compare", { patient_id, configurations }).then((r) => r.data);

export const predictUpload = (files) => {
  const formData = new FormData();
  if (files.CNV) formData.append("cnv_file", files.CNV);
  if (files.Methy) formData.append("methy_file", files.Methy);
  if (files.miRNA) formData.append("mirna_file", files.miRNA);
  if (files.mRNA) formData.append("mrna_file", files.mRNA);
  return api
    .post("/predict/upload", formData, { headers: { "Content-Type": "multipart/form-data" } })
    .then((r) => r.data);
};

export const explainModality = (patient_id, selected_modalities) =>
  api.post("/explain/modality", { patient_id, selected_modalities }).then((r) => r.data);

export const explainIG = (patient_id, selected_modalities, target_class = null, top_k = 12) =>
  api.post("/explain/integrated-gradients", { patient_id, selected_modalities, target_class, top_k }).then((r) => r.data);

export const explainSHAP = (patient_id, selected_modalities, target_class = null, top_k = 12) =>
  api.post("/explain/features", { patient_id, selected_modalities, target_class, top_k }).then((r) => r.data);

export const getGlobalExplain = () => api.get("/explain/global").then((r) => r.data);

export const explainPrediction = (patient_id, selected_modalities, target_class = null, top_k = 10) =>
  api.post("/explainability/explain", { patient_id, selected_modalities, target_class, top_k }).then((r) => r.data);

export const explainUpload = (files, top_k = 10) => {
  const formData = new FormData();
  if (files.CNV) formData.append("cnv_file", files.CNV);
  if (files.Methy) formData.append("methy_file", files.Methy);
  if (files.miRNA) formData.append("mirna_file", files.miRNA);
  if (files.mRNA) formData.append("mrna_file", files.mRNA);
  return api
    .post(`/explainability/explain-upload?top_k=${top_k}`, formData, {
      headers: { "Content-Type": "multipart/form-data" },
    })
    .then((r) => r.data);
};
