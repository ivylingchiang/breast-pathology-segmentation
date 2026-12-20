# Notice: model weights of DualPFM-ISE (not for redistribution)

These weights are given to the course staff of 2026 Machine Learning (Department of Electrical Engineering, National Cheng Kung University) **only to grade the final project of Group K**.

**Do not:**
- redistribute these files;
- publish or upload them, for example to Hugging Face, GitHub or a public drive;
- share them, or models derived from them, with anyone else;
- use them for commercial purposes.

## Why

| File | Fine-tuned from | Licence of the pretrained encoder |
|---|---|---|
| `weights/w_uni2h_e6_lr5e-05_base_sd43/final.pt` | [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (Mahmood Lab) | CC-BY-NC-ND 4.0, gated access with terms of use |
| `weights/w_hopt0_e6_lr5e-05_base_sd43/final.pt` | [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (Bioptimus) | Apache 2.0 |
| `weights/w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42/final.pt` | UNI2-h | CC-BY-NC-ND 4.0, gated access with terms of use |
| `weights/w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43/final.pt` | UNI2-h | CC-BY-NC-ND 4.0, gated access with terms of use |
| `weights/w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44/final.pt` | UNI2-h | CC-BY-NC-ND 4.0, gated access with terms of use |

- **UNI2-h.** Its licence and terms of use allow non-commercial academic research only. They forbid distributing, publishing or reproducing the model, and they also cover models derived from it. Four of the five files are fine-tuned from UNI2-h.
- **Training data.** All five models were trained on the course release of the TIGER data, which is licensed CC BY-NC 4.0 (non-commercial).
- **Your own copy.** To use UNI2-h for your own work, request access on its Hugging Face page and accept its terms.

## Checking and using the files

- **Checksums.** Compare each file's SHA-256 with `SHA256SUMS` in this folder, or with `results/final_w7/weights_sha256.txt` in the repository.
- **Using them.** Put the `weights/` folder at the root of the repository. Then follow step 3 of "Reproduce the final model" in the README. Each `final.pt` includes its training config.
- **Encoder configs.** To build the two encoders, `timm` reads their configs from Hugging Face (`hf-hub:MahmoodLab/UNI2-h`, `hf-hub:bioptimus/H-optimus-0`). Both repositories are gated. The machine therefore needs a Hugging Face account with access to both, or a Hugging Face cache that already holds them: `python scripts/download_weights.py --fm uni2h hopt0 --fm-only` fills it.

---

# 權重使用聲明：DualPFM-ISE 模型權重（不得散布）

本權重僅提供給 2026 機器學習課程（成大電機系）助教，**用於評分 Group K 的期末專題**。

**請勿：**
- 轉傳本權重；
- 公開或上傳（如 Hugging Face、GitHub、公開雲端硬碟）；
- 將本權重或由其衍生的模型提供給其他人；
- 用於商業用途。

**原因：**
- **UNI2-h。** 5 個檔案中有 4 個由 UNI2-h 微調而來。UNI2-h 採 CC-BY-NC-ND 4.0 授權，並需申請存取。其使用條款只允許非商業的學術研究，並禁止散布、公開或複製該模型及其衍生模型。
- **H-optimus-0。** 另 1 個檔案由 H-optimus-0 微調，採 Apache 2.0 授權。
- **訓練資料。** 訓練資料為 TIGER 的課程版本，採 CC BY-NC 4.0 授權。

**驗證：** 檔案的 SHA-256 列於本資料夾的 `SHA256SUMS`。
