# 病理影像四類分割：手動訓練操作說明

此專案提供 U-Net / DeepLabv3+ 與 CE / CE+Dice 的四組基礎實驗，以及 U-Net++、FPN、SegFormer-B0 三組追加模型實驗。環境、資料與程式檢查已完成；A-D 四組已於 2026/12/01 完成。以下保留各階段的手動操作指令，追加實驗見第 10 節。

## 1. 啟用專用 Conda 環境

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
python -m tigerseg.check_env
```

目前安裝 Python 3.12、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、segmentation-models-pytorch 0.5.0。這是 Conda 環境，PyTorch 與應用套件透過該環境的 pip 安裝，沒有修改 base 環境。主機驅動 595.99.02 的 CUDA 13.2 相容能力可執行此 CUDA 12.8 PyTorch wheel；系統驅動版本與 PyTorch 自帶的 CUDA runtime 版本不必相同。

`python -m tigerseg.check_env` 只執行極小 CUDA 矩陣運算，不訓練模型。在 Codex 的隔離環境中 GPU 裝置可能不可見；在你自己的主機終端機執行上述命令即可。GPU 不可用時訓練程式會明確報錯，不會自動改用 CPU。

啟動前可先用 `nvidia-smi` 確認 GPU 使用情況，避免與其他訓練競爭資源。訓練程式一次只執行一組模型。

## 2. 資料與檢查

程式直接支援目前分開存放的兩個資料包，不需搬動或再解壓：

- Patch 根目錄：`/home/kevin/Desktop/ML_Final/Tiger/TIGER_4class_patches512_student_v5/TIGER_4class_student`
- ROI 根目錄：`/home/kevin/Desktop/ML_Final/Tiger/TIGER_4class_fullROI_student_v5/TIGER_4class_student`

如果未來合併成同時含有 `patches` 和 `rois` 的目錄，可將 `/home/kevin/Desktop/ML_Final/configs/base.yaml` 的 `data_root` 改成該根目錄。設定檔中的相對路徑一律相對於專案根目錄，與 shell 的當前目錄無關。

重做完整檢查：

```bash
python -m tigerseg.check_data --full --checksums
python -m pytest -q
```

資料檢查包含固定切分、病人不重疊、檔名集合、PNG 尺寸與模式、所有 mask 數值與像素統計、valid mask 一致性、16 組 patch/ROI 原始像素對齊，以及資料包提供的 SHA256 清單。這是資料完整性檢查，不會訓練模型或依 Test 結果選設定。

環境檢查報告：`/home/kevin/Desktop/ML_Final/output/environment_check.json`。
資料檢查報告：`/home/kevin/Desktop/ML_Final/output/data_check.json`。

## 3. 先手動做少量樣本過擬合測試

```bash
python -m tigerseg.train --config configs/A_unet_ce.yaml --run-name overfit_A --overfit 4 --epochs 200 --patience 0 --workers 0
```

此命令挑選 4 張包含多種類別的 Train patch，關閉資料增強，並用同一批圖做診斷評估。它不使用 Validation 或 Test 選模型。觀察 loss 是否明顯下降，以及訓練樣本的 mIoU 是否逐漸接近 1；若沒有，應先查明資料、標籤或最佳化問題，再繼續正式實驗。

這個測試每個 epoch 通常只有一個 batch，因此 200 epochs 約為 200 次參數更新，不能與全訓練集的 200 epochs 直接相比。此結果不能當作正式 Validation 成績。

輸出目錄：`/home/kevin/Desktop/ML_Final/runs/overfit_A`。

## 4. 再手動做 baseline 短跑

```bash
python -m tigerseg.train --config configs/A_unet_ce.yaml --run-name smoke_A --epochs 5
```

這會使用完整 Train 和 Validation 各跑 5 epochs。觀察每 epoch 時間、Validation 分數、loss 和峰值顯存，再決定 batch size 是否需要調整。CSV 的 `peak_gpu_gib` 是本程式 PyTorch tensor 的峰值配置量，不包含其他程式與所有 CUDA runtime 額外開銷。

輸出目錄：`/home/kevin/Desktop/ML_Final/runs/smoke_A`。正式 A 實驗會重新從 ImageNet encoder 開始，不會沿用 smoke_A 權重。

## 5. 手動執行四組正式實驗

確認前面兩個階段正常後，執行：

```bash
python -m tigerseg.run_suite
```

| 名稱 | 架構 | Encoder | Loss |
|---|---|---|---|
| A_unet_ce | U-Net | ResNet34 | CE |
| B_unet_ce_dice | U-Net | ResNet34 | 0.5 CE + 0.5 Dice |
| C_deeplab_ce | DeepLabv3+ | ResNet34 | CE |
| D_deeplab_ce_dice | DeepLabv3+ | ResNet34 | 0.5 CE + 0.5 Dice |

程式依 A、B、C、D 順序執行，一次只訓練一個模型。四組共用相同資料切分、batch size、增強、seed、optimizer 與訓練預算，僅比較架構與 loss。腳本只用 Validation 選模，不執行 Test。

預設：512×512、batch 4、4 個資料讀取 worker、BF16 AMP（不支援時改 FP16）、AdamW、learning rate 1e-4、weight decay 1e-4、cosine 排程、最多 80 epochs，Validation mIoU 連續 15 epochs 未改善就停止。訓練 DataLoader 會捨棄最後不足一個 batch 的樣本，以避免 DeepLabv3+ 的 BatchNorm 遇到 batch 1；每 epoch 重新洗牌。Validation 不捨棄樣本。

增強包含同步 90 度旋轉、水平/垂直翻轉，以及僅套用在 RGB 的輕度顏色變化。影像採 ImageNet mean/std 正規化；mask 保留整數，255 在 CE、Dice 與指標全部忽略。其他（0）是正式類別。預訓練只用於 encoder，四類 decoder 隨機初始化，全部權重一起微調。

若想調整 batch size，請在正式四組開始前修改共用設定 `/home/kevin/Desktop/ML_Final/configs/base.yaml`。遇到顯存不足可從 4 改 2；先確認其他 GPU 工作已結束。維持四組設定一致，並記錄改動。隨機種子與 DataLoader RNG 已保存；不同硬體/套件下不保證逐 bit 重現。

也可以單獨訓練一組：

```bash
python -m tigerseg.train --config configs/B_unet_ce_dice.yaml
```

中斷後接續單組：

```bash
python -m tigerseg.train --resume runs/B_unet_ce_dice/last.pt
```

接續整套：

```bash
python -m tigerseg.run_suite --resume
```

接續會恢復模型、optimizer、scheduler、AMP scaler 與 RNG。已完成的組別會跳過。若已有同名實驗，程式會要求使用 resume 或新名稱，避免覆寫既有結果；若程式在第一個 epoch 完成前中斷，尚無 last.pt，請用新的 `--run-name` 重跑該組，或先把未完成的輸出資料夾另存。

## 6. 看訓練結果

每組輸出放在 `/home/kevin/Desktop/ML_Final/runs/組別名稱`：

| 輸出名稱 | 內容 |
|---|---|
| config.json | 含 CLI 覆寫後的實際設定 |
| provenance.json | 套件、GPU、資料 manifest 雜湊與預訓練來源說明 |
| history.csv | 每 epoch 的 loss、mIoU、Dice、時間與顯存 |
| learning_curves.png | 訓練完成後產生的 loss/mIoU 曲線 |
| best_validation.json | 最佳 epoch 的各類 Validation 指標 |
| best.pt | 最佳 Validation mIoU 的模型，供推論 |
| last.pt | 最近完成 epoch 的完整訓練狀態，供接續 |
| status.json | 執行狀態 |

四組比較總表為 `/home/kevin/Desktop/ML_Final/runs/comparison.json`。以四類 mIoU 選擇模型，同時分析原位癌、正常腺體是否改善，不以 Test 挑選模型。

指標先累積整個集合的有效像素 confusion matrix，再計算各類 IoU/Dice 與四類平均。某類在標籤和預測都不存在時，該類指標記為 null，且不納入平均。Dice loss 則先彙整一個 batch 的像素，只平均該 batch 標籤中出現的類別；CE 仍會懲罰預測成未出現類別的錯誤。Validation loss 是依有效像素數加權的 batch loss，與完整集合 Dice 指標的計算方式不同。

## 7. 手動輸出 Validation 預測並拼回 ROI

以下先以 A 示範，可將 checkpoint 路徑換成你選擇的組別：

```bash
python -m tigerseg.evaluate --checkpoint runs/A_unet_ce/best.pt --split validation --reconstruct
```

輸出位置：`/home/kevin/Desktop/ML_Final/runs/A_unet_ce/evaluation/validation`。

- `patches`：同名 512×512 單通道 PNG；有效像素是 0、1、2、3，忽略位置為 255。
- `metrics.json`：整體與各類評估指標、confusion matrix、checkpoint hash。
- `rois`：依 manifest 座標拼接、裁掉補值後的完整 ROI 整數標籤圖。
- `roi_metrics.csv`、`roi_metrics.json`：每個 ROI 的結果。
- `previews`：mIoU 最高與最低各三張 ROI 的「原圖 / 標籤 / 預測」對照，方便分析案例。

拼接後會確認完整 ROI 的 confusion matrix 與 patch 評估完全相同。相同輸出目錄已存在時，請指定新的 `--output`，避免混入舊結果。

## 8. 方法確定後，再手動做 Test 最終評估

將下面 A 換成根據 Validation 選出的組別。`--final` 用來避免不小心把 Test 當作一般調參評估：

```bash
python -m tigerseg.evaluate --checkpoint runs/A_unet_ce/best.pt --split test --final --reconstruct
```

此階段只推論與評分，不更新權重。若要比較 baseline 與最終方法，可在全部設定鎖定後，各評估一次。不要看 Test 結果後繼續挑 loss、模型或 checkpoint。

## 9. 重建環境與來源

可在專案根目錄依環境定義重建：

```bash
conda env create --prefix /home/kevin/Desktop/ML_Final/.conda-final-copy --file /home/kevin/Desktop/ML_Final/environment.yml
```

`/home/kevin/Desktop/ML_Final/requirements-lock.txt` 記錄本次實際 pip 套件版本；`/home/kevin/Desktop/ML_Final/conda-explicit.txt` 記錄 Linux-64 Conda 基礎套件。建立對應 Python/Conda 基礎後，可用 `python -m pip install -r requirements-lock.txt` 還原應用套件。

ImageNet encoder 權重已預先快取；可執行 `python -m tigerseg.prepare_weights` 重新下載與確認。來源與 revision 記錄在 `/home/kevin/Desktop/ML_Final/output/pretrained_weights.json`。快取在專案的 `.cache` 內。

來源與工具：

- 課程說明：`/home/kevin/Desktop/ML_Final/Final_project_1124.pdf`。
- 課程資料來源、標註限制及授權：`/home/kevin/Desktop/ML_Final/Tiger/TIGER_4class_patches512_student_v5/TIGER_4class_student/SOURCES_AND_LICENSE.txt`。
- 模型程式：[segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)，MIT 授權，採用套件實作的 U-Net、DeepLabv3+ 與 ResNet34 encoder。
- 權重：SMP Hub 的 [resnet34.imagenet](https://huggingface.co/smp-hub/resnet34.imagenet)，具體 revision 見權重紀錄。
- 訓練框架：[PyTorch](https://pytorch.org/get-started/previous-versions/)。
- 本專案的資料處理、訓練/評估腳本、測試與操作說明由 Codex 協助建立；報告應揭露此工具使用，並由組員確認方法與實驗結果。

只有課程影像參與本專題訓練。這份課程衍生四類標籤不是官方完整七類遮罩；資料說明中的來源、授權與標註限制應保留在報告中。

## 10. 追加模型實驗 E-G

| 名稱 | 架構 | ImageNet encoder | Loss | 比較目的 |
|---|---|---|---|---|
| E_unetplusplus_ce_dice | U-Net++ | ResNet34 | 0.5 CE + 0.5 Dice | 與 B 比較不同 decoder 的效果 |
| F_fpn_ce_dice | FPN | ResNet34 | 0.5 CE + 0.5 Dice | 與 B、D 比較多尺度特徵融合架構 |
| G_segformer_b0_ce_dice | SegFormer | MiT-B0 | 0.5 CE + 0.5 Dice | 比較輕量 Transformer encoder/decoder；此組同時改變 backbone |

三組沿用相同的資料、切分、512×512 輸入、batch 4、seed 42、1e-4 learning rate、資料增強、80 epochs 上限與 patience 15。此階段只新增架構，不加入類別加權或重取樣。ResNet34 與 MiT-B0 預訓練設定的 RGB 範圍、ImageNet mean/std 相同。MiT-B0 來源為 [SMP Hub ImageNet encoder](https://huggingface.co/smp-hub/mit_b0.imagenet)，revision 記錄於 `/home/kevin/Desktop/ML_Final/output/pretrained_weights_additional_20261201.json`。三組均重新初始化四類 decoder，以課程 Train 微調，不使用外部語意分割預訓練資料。

先準備新增權重（已完成時可跳過）：

```bash
python -m tigerseg.prepare_weights \
  --configs configs/E_unetplusplus_ce_dice.yaml configs/F_fpn_ce_dice.yaml configs/G_segformer_b0_ce_dice.yaml \
  --output output/pretrained_weights_additional_20261201.json
```

接續七組實驗並產出新總表：

```bash
python -m tigerseg.run_suite --resume \
  --configs A_unet_ce B_unet_ce_dice C_deeplab_ce D_deeplab_ce_dice E_unetplusplus_ce_dice F_fpn_ce_dice G_segformer_b0_ce_dice \
  --comparison-output runs/comparison_extended.json
```

已完成的 A-D 會跳過，不重新訓練。E-G 依序執行。新總表保存在 `/home/kevin/Desktop/ML_Final/runs/comparison_extended.json`，並包含各類 IoU/Dice；執行狀態在 `/home/kevin/Desktop/ML_Final/runs/comparison_extended.status.json`。原四組的總表維持在 `/home/kevin/Desktop/ML_Final/runs/comparison.json`。

如果本次已在背景執行，不要重複啟動；可用以下指令查看紀錄：

```bash
tail -f /home/kevin/Desktop/ML_Final/runs/additional_suite_20261201.log
```

比較時除了四類 mIoU，也要檢查原位癌與正常腺體的各類分數。G 與原本模型的差異包含 encoder 與 decoder，不能把差異全部歸因於 Transformer。新增模型不保證優於 A-D，仍以 Validation 比較；全部設定確定後才進行 Test 最終評估。


## 11. TIGER 競賽方法改編實驗 H-J（2026-12-03）

本次重現的是三隊的**語意分割部分**，適配課程四類標籤；不包含 TIL 偵測、生存分析或原競賽完整流程，也不能將課程 mIoU 與原競賽分數直接比較。三隊公開來源與差異記錄在 `references/SOURCES.txt`，AIVIS 原始設定保存為純文字供核對。

| 方法 | 本次架構與策略 | 正式訓練設定 | 輸出 run |
|---|---|---|---|
| Biototem 改編 | 原公開 VAN-B2 + LikeUPerHead + FCN 輔助頭；CE/Dice、label smoothing 0.08；Train patch 類別加權取樣 | batch 4、Adam 1e-4、最多 80 epochs、patience 15、seed 42 | H_biototem_van_b2 |
| TIAger 改編 | SMP EfficientNet-B0 U-Net；H&E 染色擾動；平方分母 soft Jaccard loss；三個種子機率平均 | batch 4、Adam；encoder 凍結 10 epochs（lr 0.003），全網微調 50 epochs（lr 0.0004）；seed 42/43/44 | I_tiager_seed42/43/44 → I_tiager_ensemble |
| AIVIS 改編 | ResNet101-V1c 通道注意力 + 原公開 UPer-UHead-V2 結構 + FCN 輔助頭；兩個種子機率平均 | batch 2、AdamW 2e-4、weight decay 0.01、epoch polynomial LR；最多 80 epochs、patience 15；seed 42/43 | J_aivis_seed42/43 → J_aivis_ensemble |

共同使用原指定 Train 3583 / Validation 764；這個執行器不評估 Test。全部輸入為課程原尺寸 512×512，忽略 255。只用 ImageNet 分類 encoder 權重，decoder/注意力新增參數隨機初始化；不載入原競賽訓練完成的分割權重，避免資料重疊。預訓練 URL、revision、參數量及直接下載檔案 SHA256 見 `output/pretrained_weights_competition_20261203.json`。

與原方法的差異：

- Biototem 原始主動 crop 取樣改成以現有 Train patch 的有效類別比例計算權重，類別權重依課程映射為 `[1,3,20,10]`；每 epoch 有放回抽取 3583 次，沿用 drop-last。loss 使用本專案的 masked CE/Dice 實作，沒有原始的逐像素損失截斷。四類均保留。
- VAN 的 ImageNet BatchNorm 統計在部分病理 patch 上會造成 LKA 輸出溢位。新訓練開始前，先以**完整、未增強的 Train** 做一次無梯度 encoder BatchNorm 統計校正：重設 running statistics、cumulative average、停用 DropPath/dropout。之後恢復原 BatchNorm momentum 並正常訓練。未使用 Validation/Test 估計統計，也不修改預訓練參數；resume 從 checkpoint 保留統計、不重做校正。RGB 正規化沿用 Biototem 公開設定的 ImageNet mean/std。
- TIAger 原始為 TensorFlow Efficient-UNet；此處使用 PyTorch SMP 的 U-Net decoder，不宣稱逐層等同。原 5-fold 選三個模型改成在固定 Train 上以三種種子訓練，均以固定 Validation mIoU 選各自 checkpoint，再做固定等權集成；不重新切分，不套用原二組織閾值/形態學操作。H&E augmentation 為固定光密度矩陣的濃度縮放與偏移，保留白色及無效區域；不是原作者染色增強的完整重現。凍結期間 encoder 的 BatchNorm 統計也保持固定。
- AIVIS 依作者提供的 `config_folder_1.py` 與公開自訂 backbone/head 重新實作原結構，避免安裝不相容的舊 MMCV CUDA 套件；SyncBN 改單卡 BatchNorm。原 fold-1/fold-2 模型改固定 Train 的兩種種子。原 1024 crop / stride 512 的滑窗改課程既有 patch 與座標重組；50,000 iterations 與 iteration warmup 改本專題 epoch 預算、epoch polynomial schedule 與 early stopping。通道注意力權重沒有 ImageNet 對應參數，因此隨機初始化。

這三組同時改變架構與訓練策略，屬於方法整體比較，不能當作單一因素消融。集成取 softmax 後的等權機率平均，再 argmax 四類；不是平均 logits。集成 checkpoint 自含全部成員權重，不依賴成員權重的原始絕對路徑。Validation 輸出使用既有 ROI 重組流程，檢查 patch 與 ROI confusion matrix 完全一致。

環境沿用 `conda activate /home/kevin/Desktop/ML_Final/.conda-final`，沒有升降級現有套件。重做 GPU 小批次檢查（只用 Train，不保存診斷權重）：

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -m tigerseg.smoke_competition
```

按順序啟動或中斷後續跑（已完成的成員會跳過；未完成成員從 last.pt 恢復）：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_competition_methods
```

同一時間只能啟動一個此執行器；背景已有執行時不要再啟動。檢查進度：

```bash
tail -f /home/kevin/Desktop/ML_Final/runs/competition_methods_20261203.log
cat /home/kevin/Desktop/ML_Final/runs/competition_methods.status.json
```

每個成員保存 `best.pt`、`last.pt`、`history.csv`、`learning_curves.png`。H 單模型與 I/J 集成各輸出 `evaluation/validation/`，內含整數 patch/ROI PNG、各類分數與高低分 ROI 圖。新總表 `runs/comparison_competition.json` 逐組完成後更新，包含原 A-G 與新增三個方法；原總表保留。最終最佳模型僅依 Validation 選出，Test 仍須在模型設定凍結後另行執行。


## 12. 標準 UPerNet 與 EfficientNet-B0 消融程式（2026-12-06）

本節程式已建立，正式訓練由使用者手動啟動。沿用 conda `ml-final`，不需新增 MMCV 或變更套件版本。所有設定使用固定 Train/Validation、512×512、四類整數標籤、ignore=255；執行器不評估 Test。舊 A-J 結果與設定保留。

### 實驗與比較關係

| Config/run 名稱 | Loss | 染色增強 | Train 加權取樣 | 對照目的 |
|---|---|---|---|---|
| L0_efficientb0_ce_dice | 0.5 CE + 0.5 Dice | 關 | 關 | EfficientNet-B0 U-Net 基準；可與 B 的 ResNet34 U-Net 比較 encoder |
| L1_efficientb0_ce_dice_stain | 0.5 CE + 0.5 Dice | 開 | 關 | 相對 L0 只增加 stain augmentation |
| L2_efficientb0_jaccard_stain | Jaccard | 開 | 關 | 相對 L1 只更換 loss |
| L3_efficientb0_ce_dice_stain_sampling | 0.5 CE + 0.5 Dice | 開 | 開 | 相對 L1 只增加取樣策略 |
| L4_efficientb0_jaccard_stain_sampling | Jaccard | 開 | 開 | 相對 L2 只增加取樣；與 L3 比較 loss |

L0-L4 全部使用 batch 4、AdamW、lr=1e-4、weight decay=1e-4、cosine schedule、最多 80 epochs、patience 15、seed 42。encoder 從第一個 epoch 就參與訓練，沒有舊 TIAger 的 0.003 decoder warmup。除了表中因素，其餘設定相同。Jaccard 沿用原 TIAger 的平方分母與 epsilon=1，保留 ignore masking；不是另換成套件內可能不同定義的 Jaccard。這一輪可以判斷低學習率配置下的 loss/增強/取樣差異，不能單憑與舊 I 組的差距斷定之前失敗的唯一原因。

取樣權重為 `[1,1,5,10]`，順序是其他、侵襲性腫瘤、原位癌、正常腺體。這是事先設定的啟發式 patch 取樣權重，不是 CE 類別權重；依每個 Train patch 的有效類別像素比例計算，使用有放回抽樣。沒有使用 Validation/Test 統計調整權重，也不保證每個 batch 都含四類。

`K_van_b2_upernet` 繼承 H 的全部設定，只將 `LikeUPerHead` 換成標準 UPerNet 主解碼器：adaptive pooling bins 1/2/3/6、512 channels、PSP bottleneck、由上而下 FPN、在最細 feature map 融合、dropout 0.1。VAN-B2 encoder、ImageNet 初始化來源、四類輸出、輔助 FCN、Train-only BN 校正、loss、取樣、batch 與訓練預算沿用 H。解碼器通道數與參數量的改變屬於這個 decoder 替換的一部分。原 H 無須重跑。

實作入口：

- `tigerseg/upernet.py`：標準 UPerNet head，原生 PyTorch，單卡 BatchNorm。
- `tigerseg/models.py`：`architecture: van_upernet` 建模入口。
- `tigerseg/run_ablations.py`：依序訓練、resume、Validation 分數與少數類別診斷。
- `tigerseg/ensemble.py`：手動選擇完成訓練的成員，打包等權機率集成。

### 手動開始

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
```

只列出設定，不啟動訓練、不寫入結果：

```bash
python -m tigerseg.run_ablations --group all --list
```

建議先執行 EfficientNet 的五組對照（L0 → L1 → L2 → L3 → L4）：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations --group efficient --resume
```

單獨執行 VAN＋標準 UPerNet：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations --group van --resume
```

一次依序執行原六組（core），完成後另輸出每組 Validation patch 與完整 ROI：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations --group core --resume --reconstruct
```

`--resume` 會跳過同設定、已完成的 run，未完成者從 `last.pt` 恢復 optimizer、scheduler、AMP 與 RNG。若已建立 run，不能修改原 config 後直接 resume。現在會在第一個 batch 前保存 epoch 0 的 `last.pt`；即使首個 epoch 尚未完成也可以續訓。舊版留下的無 checkpoint 資料夾無法恢復權重；確認沒有訓練程序仍在使用後，將整個資料夾移至備份位置，再執行原指令從頭開始，保留紀錄供排查。消融執行器有程序鎖，避免重複啟動兩份消融排程；它不會中止其他專案的訓練。

只跑其中一組，也可沿用原訓練入口：

```bash
python -m tigerseg.train --config configs/L0_efficientb0_ce_dice.yaml
```

該組的續訓指令：

```bash
python -m tigerseg.train --resume runs/L0_efficientb0_ce_dice/last.pt
```

比較總表依 group 分別保存為 `runs/comparison_ablations_efficient.json`、`comparison_ablations_van.json`、`comparison_ablations_core.json`。同前綴 `.status.json` 是底層訓練進度，`.workflow.status.json` 包含後續診斷/ROI 輸出狀態，`.diagnostics.json` 提供各類真實/預測/命中像素、precision、recall、完全沒有被預測的類別。各 run 也有 `class_coverage.json`。完成所有步驟不代表四類都學好了，須一起檢查 missing_predictions 與各類 IoU。

### 選出單模型後再建立集成

先根據 Validation 選出能辨識四類的配置，再為該配置訓練另外兩個種子。以下以 L1 作示範，不代表預先指定 L1 為贏家；第一個種子是前面已完成的 `L1_efficientb0_ce_dice_stain`。

```bash
python -m tigerseg.train --config configs/L1_efficientb0_ce_dice_stain.yaml --seed 43 --run-name L1_efficientb0_ce_dice_stain_seed43
python -m tigerseg.train --config configs/L1_efficientb0_ce_dice_stain.yaml --seed 44 --run-name L1_efficientb0_ce_dice_stain_seed44
```

組合三個完成的成員，並評估/重組 Validation：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -m tigerseg.ensemble \
  --members L1_efficientb0_ce_dice_stain L1_efficientb0_ce_dice_stain_seed43 L1_efficientb0_ce_dice_stain_seed44 \
  --run-name L1_efficientb0_stain_ensemble
```

成員一律使用各自的 `best.pt`。不同種子仍只在同一個固定 Train 上訓練，不建立新 fold；Test 不參與選擇。集成先 softmax 再等權平均，四類 argmax；checkpoint 自含成員權重。命令會檢查成員已完成、資料 manifest 相符、沒有 diagnostic overfit，拒絕重複成員與覆蓋既有輸出。加 `--assemble-only` 可只在 CPU 打包，不執行 GPU 推論；之後可用 `tigerseg.evaluate --checkpoint ... --split validation --reconstruct` 手動評估。

### 短批次驗證與來源

```bash
python -m pytest -q
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -m tigerseg.smoke_competition \
  --configs configs/K_van_b2_upernet.yaml configs/L0_efficientb0_ce_dice.yaml configs/L1_efficientb0_ce_dice_stain.yaml configs/L2_efficientb0_jaccard_stain.yaml configs/L3_efficientb0_ce_dice_stain_sampling.yaml configs/L4_efficientb0_jaccard_stain_sampling.yaml \
  --output output/ablations_gpu_smoke_20261206.json
```

短批次檢查僅用 Train，做一次更新後丟棄模型，檢查有限 loss/gradient、四類輸出、eval 前向與顯存；不產生正式權重或最終分數。VAN 為確認校正流程，另做一次完整 Train 的無梯度 BN 校正。

UPerNet decoder 依 [OpenMMLab UPerHead v1.2.2](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/models/decode_heads/uper_head.py) 的 PSP/FPN 結構以原生 PyTorch 改編，保留 Apache-2.0 聲明與 `references/OpenMMLab_LICENSE`；不載入 ADE20K/其他語意分割權重。VAN 與 EfficientNet 的 ImageNet encoder 權重沿用先前快取與來源記錄。新增實驗未改變課程資料與切分。


## 13. 新增文獻／Kaggle 方向 M-R（2026-12-06）

原 K、L0-L4 六組保持原設定；此階段新增七組，`core` 加 `research` 共十三組。第 14 節另加 S0-S5 後，`--group all` 包含十九組。這裡記錄的是當時的程式建置；M-R 後續訓練結果可見 `runs/comparison_ablations_research.json`。這七組是課程資料適配實驗，不能宣稱重現原競賽分數或完整訓練流程。

| Run / YAML 名稱 | 模型與策略 | 預訓練 | 主要比較 |
|---|---|---|---|
| M0_mit_b2_unet | MiT-B2 + SMP U-Net；CE/Dice | ImageNet | 與 L0 / B 比較 encoder |
| M1_mit_b3_unet | MiT-B3 + SMP U-Net；CE/Dice | ImageNet | 與 M0 比較骨幹規模 |
| N_nnunet2d_pathology_adapt | 官方 PlainConvUNet 2D；InstanceNorm、deep supervision、SGD、平衡取樣、染色增強 | 無；隨機初始化 | nnU-Net-for-Pathology 思路的課程適配組 |
| P0_dualscale_resnet34_sameview | 兩個 ResNet34 U-Net 分支，輸入相同中心影像，特徵融合 | 兩個 ImageNet encoder | P1 的相同視野控制組 |
| P1_dualscale_resnet34_context2 | 相同雙分支結構，額外讀取中心周圍 2 倍視野 | 兩個 ImageNet encoder | 對照 P0 檢查周圍視野的效益 |
| Q_convnext_tiny_unet | ConvNeXt-Tiny + SMP U-Net；CE/Dice | 明確選 fb_in1k | 現代 CNN encoder 對照 |
| R_segnext_small | MSCAN-S + LightHamHead，四類 CE | 官方 MSCAN-S ImageNet | SegNeXt-S 課程適配組 |

M0/M1/Q 沿用 L0 的 AdamW、lr 1e-4、batch 4、80 epochs 上限、patience 15、seed 42。P0/P1 使用 batch 2、其餘沿用 B；P0/P1 設定只有 run_name 與 context_scale 不同，參數量相同。N/R 另有方法相關訓練設定，因此屬整套方法比較，不是單一因素消融。

### N 組：與官方 nnU-Net-for-Pathology 的關係

使用 `dynamic-network-architectures==0.3.1` 的官方 `PlainConvUNet`，六層通道 `[32,64,128,256,512,512]`、每層兩次卷積、InstanceNorm、LeakyReLU、可學習上採樣與 deep supervision。訓練使用 SGD lr=0.01、momentum=0.99、Nesterov、weight decay=3e-5、polynomial power=0.9、梯度裁切 12；batch 2、80 epochs 上限、patience 20。

Loss 為 masked CE 加 foreground batch Dice（類別 1-3；類別 0「其他」仍參與 CE）。多尺度 supervision 使用 nearest 方式縮放整數標籤，保留 255；權重依解析度為 1、1/2、1/4…並排除最粗一層後正規化。驗證與輸出只使用最高解析度四類預測。

平衡取樣採「均勻選一個出現過的類別，再均勻選含該類別的 Train patch」所對應的混合機率。這是配合課程固定 patch 的近似，並非原框架從 WSI 內動態定位 annotation 的完整流程；不能保證像素平衡或每批都有四類。染色擾動沿用本專案固定 H&E 光密度方法，亦不是原論文所有增強的逐項重現。

**沒有啟用官方自動 planner、原始 trainer 的全部邏輯、自動五折或 WSI 動態採樣**。我們明確使用課程原切分、原 patch、共同正規化與既有訓練/續訓流程。若報告此結果，應稱「nnU-Net 2D／Pathology 策略改編組」，不能稱完整官方 nnU-Net-for-Pathology 重現。

### P 組：雙尺度資料與模型

P1 的中心分支讀既有 512×512 patch；context 分支使用同一 ROI 的 RGB 原圖，以 patch 座標為中心取 1024×1024，再縮至 512×512。ROI 邊界之外補白。程式檢查 patch、ROI 的 split 與 patient_id 一致，**不讀取 context ROI 的標籤**。訓練只讀 Train ROI；Validation 推論只讀 Validation ROI。中心目標仍是原有四類 mask 與 valid mask，255 不參與 loss。

兩個視野共用 ColorJitter 參數、染色擾動參數、旋轉與翻轉；中心視野的增強結果與相同亂數種子的單視野處理相同。模型使用兩套 U-Net 的 decoder 特徵，將 context 特徵中央區域裁出並放大，與中心特徵融合，再輸出中心四類 logits。

這是 **HookNet-inspired 的中心對齊 late feature fusion**；不是原 HookNet 的 valid-convolution hooking 實作。P0 使用相同雙分支與參數量，但兩個分支都看中心影像，作為額外視野的控制。P0 回傳三通道，P1 資料回傳 `[local RGB, context RGB]` 六通道，模型內部分開處理；通用 train/evaluate/ROI 重組皆已接通。舊版 `probability_ensemble` 的成員必須有相同 context_scale；第 15 節新增的專家融合器另行處理單視野與 P1 的輸入分流。

### R 組：SegNeXt-S 適配

沿用作者的 MSCAN-S（`[64,128,320,512]`、depths `[2,2,4,2]`、多尺度卷積注意力）與 LightHamHead 結構（256 channels、GroupNorm、NMF rank 16）。Backbone 僅載入官方 ImageNet 分類預訓練，隨機初始化四類 head；不使用 ADE20K 分割權重。

為配合現有 PyTorch/CUDA，MSCAN 移除 MMCV registry 並以 native BN/初始化替代，HamHead 改為原生 PyTorch。NMF 更新固定使用 FP32；訓練時基底隨機初始化，驗證時使用保存於 checkpoint 的固定初始基底，以避免每次評估隨機漂移。舊程式中的 CUDA 硬編碼已改成輸入裝置。單卡 BN 替代 SyncBN。開始訓練前使用原有的完整 Train-only BN 校正。

設定使用 AdamW lr=6e-5、head lr 倍率 10、weight decay=0.01、epoch polynomial schedule、80 epochs 上限、patience 15。原論文 iteration warmup、訓練長度、ADE20K 資料與部分 optimizer paramwise 規則沒有完整照搬；應稱 SegNeXt-S 課程適配。

### 環境、權重與手動指令

本機本次可用環境是專案內的 `.conda-final`；以完整路徑啟用，不依賴環境名稱。只增加 `dynamic-network-architectures==0.3.1` 和 `einops==0.8.1`，Torch 2.9.1+cu128、torchvision 0.24.1+cu128、SMP 0.5.0、timm 1.0.31 保持不變。重建環境時 `requirements.txt` 已包含這兩個額外依賴；若在另一個已建好的環境補裝，可在該環境執行 `python -m pip install -r requirements-research.txt`。

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
```

新權重已快取；來源/revision 記錄在 `output/pretrained_weights_research_20261206.json`。如需重新準備（此命令只用 CPU 建模，不訓練）：

```bash
OPENBLAS_NUM_THREADS=1 python -m tigerseg.prepare_weights \
  --configs configs/M0_mit_b2_unet.yaml configs/M1_mit_b3_unet.yaml configs/N_nnunet2d_pathology_adapt.yaml configs/P1_dualscale_resnet34_context2.yaml configs/Q_convnext_tiny_unet.yaml configs/R_segnext_small.yaml \
  --output output/pretrained_weights_research_20261206.json
```

先列出目前全部設定，不訓練：

```bash
python -m tigerseg.run_ablations --group all --list
```

只跑本次新增七組（M0 → M1 → N → P0 → P1 → Q → R），完成後輸出 Validation 整數 mask、ROI、對照圖與各類診斷：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations --group research --resume --reconstruct
```

執行全部設定（目前含 K/L、M-R 與第 14 節 S0-S5 共十九組）；已完成且設定相符者會跳過：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations --group all --resume --reconstruct
```

分組可選 `efficient`（L0-L4）、`van`（K）、`core`（原六組）、`mit`（M0/M1）、`nnunet`（N）、`context`（P0/P1）、`convnext`（Q）、`segnext`（R）、`research`（新七組）、`all`（目前十九組，含第 14 節 S0-S5）。可先用 `--group mit` 篩選較容易銜接的模型。單一模型仍可用 `python -m tigerseg.train --config configs/M0_mit_b2_unet.yaml`，中斷後以 `--resume runs/M0_mit_b2_unet/last.pt` 恢復。不要同時啟動多個訓練入口競爭 GPU。

M-R 七組的總表為 `runs/comparison_ablations_research.json`，目前全部十九組為 `runs/comparison_ablations_all.json`；同前綴 `.status.json` 是訓練進度，`.workflow.status.json` 涵蓋後續 ROI/診斷流程，`.diagnostics.json` 與各 run 的 `class_coverage.json` 記錄少數類別是否完全沒被預測。這些執行器不會評估 Test。

### 驗證及來源

本次七組均已用實際 512×512 Train patch 完成一次前向、反向、optimizer 更新與 eval；診斷模型隨後丟棄、不保存為正式權重。GPU 檢查結果在 `output/research_gpu_smoke_20261206.json`。CPU 測試另外涵蓋 context 的 split/patient 限制、白色 padding、成對增強、深層 supervision 的 ignore masking、平衡取樣、固定 NMF 評估、以及成對資料＋SGD＋deep supervision 的中斷續訓與不中斷訓練結果完全一致。

參考來源（只借用方法/程式/一般分類預訓練，未加入外部影像）：

- [HuBMAP 2022 第三名公開解法](https://github.com/VSydorskyy/hubmap_2022_htt_solution)：MiT-B3/B5 + U-Net；本專題 M0/M1 為固定切分的四類改編，沒有照搬外部 GTEx/HPA、pseudo-label、原二類 loss 或集成。
- [nnUNet meets pathology, MIDL 2024](https://proceedings.mlr.press/v227/spronck24a.html)、[nnU-Net-for-Pathology](https://github.com/DIAGNijmegen/nnUNet-for-pathology)、[官方 dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures)。N 使用官方網路套件與課程訓練 adapter，保留來源/授權紀錄。
- [HookNet 原始程式與論文](https://github.com/DIAGNijmegen/pathology-hooknet)：P 組為自行撰寫的 PyTorch late-fusion 改編，不使用作者的乳癌分割權重。
- [ConvNeXt](https://github.com/facebookresearch/ConvNeXt)：Q 明確使用 ImageNet-1K 的 `convnext_tiny.fb_in1k`，經 SMP/timm 載入。
- [SegNeXt 官方程式](https://github.com/Visual-Attention-Network/SegNeXt)、[OpenMMLab MSCAN-S 權重設定](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/segnext/segnext_mscan-s_1xb16-adamw-160k_ade20k-512x512.py)：backbone 移植與原始 SHA256/修改聲明見 `tigerseg/vendor/segnext/NOTICE.txt`，Apache-2.0 授權保留。

BEETLE 與 TIGER 有影像來源重疊；本專案沒有載入 BEETLE、TIGER 或其他病理任務訓練完成的分割權重。各實驗是否優於 FPN/AIVIS、是否改善原位癌，仍需正式訓練後依固定 Validation 評估，不能由這次短批次檢查判定。


## 14. SegNeXt-S 改善實驗 S0-S5（2026-12-07）

依 R 的 Validation 案例分析設計六組新實驗；保留原 R 設定與結果。這次只建立程式、推論 Train 產生固定負例表，並做診斷檢查，尚未啟動 S 組正式訓練。所有 S 組均從相同的 ImageNet MSCAN-S 初始化，decoder／融合層重新初始化；R 的分割權重僅用來離線挖 Train 負例，不用來初始化 S 模型。

| YAML / run_name | 實驗內容 | 主要對照 |
|---|---|---|
| S0_segnext_ce_dice | R 的 CE 改為 CE/Dice | R → S0，只有 loss 不同 |
| S1_segnext_mild_sampling | S0 + 溫和平衡取樣、病人機率上限 | S0 → S1，取樣策略改變 |
| S2_segnext_hard_negatives | S1 混入 15% 固定 Train 困難負例機率 | S1 → S2，加入負例分布 |
| S3_segnext_stain | S0 + H&E 染色增強 | S0 → S3，只有染色增強不同 |
| S4_segnext_context_sameview | 共享 MSCAN encoder、雙視野特徵融合，兩路看同一中心圖 | S5 的相同視野控制組 |
| S5_segnext_context2 | 與 S4 相同結構，context 看 1024×1024 後縮為 512×512 | S4 → S5，只有 context_scale 不同 |

共同沿用 R 的 batch 4、seed 42、80 epochs 上限、patience 15、AdamW lr=6e-5、head lr 倍率 10、weight decay=0.01、polynomial scheduler、BF16 與 Train-only BN 校正。S0 的 loss 是 `0.5 * CE + 0.5 * Dice`；Dice 對當批真實出現的類別平均，缺席類別的假陽性仍由 CE 懲罰。255 同時從 CE 與 Dice 排除。不同 loss 的絕對值不可直接跨組比較；以共同 Validation mIoU、各類 IoU／precision／recall 選擇模型。

### 溫和平衡與 Train 困難負例

S1 的截斷前機率為 `0.65 * uniform_patch + 0.35 * balanced_patient_class`。第二項依序均勻選擇受支持類別、含該類別的病人，再均勻選擇該病人含該類別的 patch；出現門檻為 64 個有效像素。它平衡抽樣機會，不保證像素比例或每批類別平衡。

S2 在 S1 分布中混入 15% hard-negative 分布：`0.85 * S1_pre_cap + 0.15 * hard_negative`。負例由**固定 R best.pt 在未增強的官方 Train 上推論**，評分只看 GT=0 的像素：對 argmax 誤判成非零類別的位置，平均計算 `0.25*p1 + p2 + p3`。侵襲性誤報也被計入，但較重視原位癌／正常腺體誤報；真實腫瘤像素與 255 不會被誤當成負例。這是用 Train 已有標籤挑困難的「其他」區域，沒有增添或更改標籤。

hard 分布只納入至少 1024 個 GT-other 像素且 score>0 的 patch；每位合格病人選分數最高的前 25%（向上取整），先均勻選病人，再依這些 patch 的 score 取樣。S1/S2 最後都限制單一病人總抽樣機率不超過 `2 / Train病人數`，將超額機率重新分配並保持同病人內的相對權重。比例 35%／15% 指加上病人上限之前的混合；實際分布會寫入每個 run 的 `sampling.json`。

負例檔：`output/hard_negatives/R_segnext_small_train_v1.json`。本機已準備好，包含 3583 張 Train patch、2368 張正 score，這不代表 2368 張都會進入每人前 25% 的 hard 分布。程式核對完整 Train ID、patient_id、GT-other 像素數、manifest hashes 與來源 checkpoint SHA256；拒絕 Validation/Test ID、重複／缺少 ID、變更的來源權重或資料。`last.pt`、`best.pt` 與 `provenance.json` 記錄負例檔 SHA256；續訓拒絕替換負例檔。各種子使用同一份固定來源與負例表，不能中途重新挖礦。

若在新機器尚未準備負例表，S2 執行器會在該組開始前自動建立，既有且相符的表直接重用；若 R 尚未訓練，先完成 R。手動建立命令如下（只有推論，不訓練）：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.mine_hard_negatives \
  --checkpoint runs/R_segnext_small/best.pt \
  --output output/hard_negatives/R_segnext_small_train_v1.json
```

此手動入口拒絕覆蓋既有檔案；不用在每次 S2 訓練前重跑。S2 訓練重現需一併保存負例表與來源 R 權重；S2 完成後的純推論只需要 S2 自己的 `best.pt` 與課程資料。

### 周圍視野與效能

S4/S5 共享一套 MSCAN encoder，將兩路 RGB 沿 batch 維度一起編碼，在 1/8、1/16、1/32 尺度將 context 特徵中心裁切、放大，與 local 特徵串接後透過 1×1 Conv + GroupNorm + ReLU 融合，再交給 LightHamHead。S4/S5 參數量完全相同；S0 → S4 同時增加融合結構與兩次 encoder 計算，因此需要 S4 作為 S5 的控制。

S5 沿用既有中心對齊 ROI RGB 讀取、split/patient 檢查、補白與成對增強；不讀 context 標籤。BN 校正對 Train 的兩個視野一起估計統計值。每個 DataLoader worker 可快取最近 2 張 ROI RGB，減少重複 PNG 解碼；上限固定，像素內容不變，不快取標籤。隨機訓練的命中率依樣本順序而定，不能保證訓練時間減半。

S5 的 dataset 輸出六通道 `[local RGB, context RGB]`，S4 為三通道並在模型內重用相同視野。現有 train／evaluate／ROI 重組／同輸入規格的多種子集成都可使用。舊版等權集成不混合三／六通道；第 15 節的專家融合器支援單視野與一種 context_scale 的組合。

### 手動執行

不需增加 Conda 套件。啟用現有環境：

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
```

先看設定，不訓練：

```bash
python -m tigerseg.run_ablations --group segnext_refine --list
```

建議先跑優先三組 S0 → S1 → S2，並納入 R 參考；`--resume` 跳過已完成且設定一致的 R 或 S run，未完成者從 `last.pt` 恢復：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations \
  --group segnext_priority --resume --reconstruct
```

一次跑六組 S0-S5 與 R 參考：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_ablations \
  --group segnext_refine --resume --reconstruct
```

其他分組：`segnext_loss`＝R/S0，`segnext_stain`＝S0/S3，`segnext_context`＝S0/S4/S5。`all` 現在為原十三組加 S0-S5，共十九組。優先組總表為 `runs/comparison_ablations_segnext_priority.json`，完整改善組為 `runs/comparison_ablations_segnext_refine.json`；同前綴 `.diagnostics.json` 與各 run 的 `class_coverage.json` 包含各類 precision／recall，不能只看 mIoU。

### 選定設定後做多種子確認

以下以 S0 示範，不預先認定它是贏家。把 `--config` 換成依 Validation 選定的設定；程式保留所有其他設定，只改 seed 與 run_name。原設定種子 42 使用原 run，不會重複訓練 `_seed42`。

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -u -m tigerseg.run_seeds \
  --config configs/S0_segnext_ce_dice.yaml \
  --seeds 42 43 44 --resume --reconstruct
```

支援 `--list`，不建立檔案或存取 GPU。執行時將解析完成的固定設定保存於 `output/seed_plans/`，拒絕覆寫不同設定。種子執行器與消融執行器共用程序鎖。輸出 `runs/comparison_seeds_S0_segnext_ce_dice.json` 與 `.summary.json`，後者包含各種子 mIoU、每類 IoU／precision／recall 的平均與樣本標準差（ddof=1）。數字為 0–1 比例；換成百分點請乘 100。S2 種子會檢查既有成員使用同一份固定負例表。

確認各種子皆能辨識四類後，才手動建立等權機率集成：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -m tigerseg.ensemble \
  --members S0_segnext_ce_dice S0_segnext_ce_dice_seed43 S0_segnext_ce_dice_seed44 \
  --run-name S0_segnext_ce_dice_ensemble
```

所有種子沿用同一個課程 Train，不重切 fold；Validation 用於選模，Test 不會被這些命令評估。這組訓練消融預設仍以原 patch 推論選模；前一回合的重疊推論是獨立推論實驗，不會偷偷套用到部分模型。

### 驗證與來源

單元／整合測試涵蓋取樣分布手算、病人上限、GT-other 負例篩選、資料切分與來源限制、負例表變更後拒絕續訓、相同視野控制參數量、fusion 梯度、兩視野 Train-only BN 校正、ROI 快取像素一致性、多種子摘要及 epoch 0／1 中斷後的精確續訓。真實資料取樣分布檢查：`output/segnext_refinement_sampling_check_20261207.json`。

GPU 短批次檢查指令（只用 Train；更新後的診斷模型丟棄，不保存正式權重）：

```bash
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 python -m tigerseg.smoke_competition \
  --configs configs/S0_segnext_ce_dice.yaml configs/S1_segnext_mild_sampling.yaml configs/S2_segnext_hard_negatives.yaml configs/S3_segnext_stain.yaml configs/S4_segnext_context_sameview.yaml configs/S5_segnext_context2.yaml \
  --output output/segnext_refinement_gpu_smoke_20261207.json
```

新增策略與共享 encoder 融合為本專案撰寫，沒有聲稱它們是原論文完整重現。沿用 SegNeXt 原始來源／授權、既有 CE/Dice 與固定 H&E 染色擾動。研究背景來源見 [SMP losses](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/docs/losses.rst)、[病理領域泛化實驗](https://arxiv.org/abs/2409.17063) 與第 13 節的 HookNet／SegNeXt 原始來源。實際是否改善原位癌或正常腺體仍需正式訓練判定。

## 15. 兩層專家機率融合 T0-T2

入口為 `tigerseg.run_fusion`，設定檔為 `configs/fusion_specialists.yaml`。這是**固定權重的兩層推論融合**，沒有訓練第二層神經網路，也不會重新訓練原模型。尚不能預先認定它優於單模型。

第一層：R 使用既有 seed 42；S0、S2 各自平均 seeds 42/43/44 的四類 softmax 機率；P1 使用既有 seed 42。第二層：依類別加權平均這些「專家」的機率。S0 有三個種子仍只算一組專家，不會天然取得三倍權重。

若專家 g 有 K 個種子，先算 `p_g = mean_k softmax(logits_gk / temperature_g)`；再算 `s_c = sum_g(w_gc * p_gc) / sum_g(w_gc)`；最後以 `q_c = s_c / sum_j(s_j)` 正規化，對四類共同 argmax。輸出仍為 0/1/2/3 的整數 PNG，255 沿用有效區域遮罩。temperature 預設全部為 1，沒有自動校正或搜尋。每類必須至少有一個正權重，不會拼接重疊的二值 mask。

| Profile / run_name | 比較目的 |
|---|---|
| T0_equal_experts | R、S0 種子平均、S2 種子平均，三組專家等權 |
| T1_class_weighted | 提高 S0 的正常腺體權重、S2 的侵襲性權重、R 的原位癌權重 |
| T2_class_weighted_context | 沿用 T1 的其他／侵襲性／正常腺體分數；原位癌分數改成 70% T1 + 30% P1 |

T1 的欄位順序是 `[其他, 侵襲性腫瘤, 原位癌, 正常腺體]`：R=`[.4,.3,.6,.1]`、S0=`[.4,.2,.15,.7]`、S2=`[.2,.5,.25,.2]`。這些是待驗證的固定假設，沒有把 IoU 直接當作權重。T2 加入 P1 後，四類競爭仍可能改變其他類別的最終預測；不保證正常腺體不受影響。

融合器使用最寬視野的 dataset：T0/T1 讀三通道中心 RGB；T2 讀六通道 `[中心 RGB, context RGB]`。R/S0/S2 只接收前三通道，P1 接收完整六通道。只支援單視野加上一種 context_scale，不混用 scale 2 與 scale 4；所有成員都必須是相同官方資料、已完成的非 debug run。沿用原 patch 評估，不額外套用 overlap/TTA。

### 手動執行

不需新增套件。以下指令只會做組裝與 Validation 推論；不訓練、不讀 Test 做選模。

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1

# 先檢視三組固定設定，不建立輸出、不存取 GPU。
python -m tigerseg.run_fusion --list

# 依序執行三組 Validation，輸出 patch、完整 ROI 與對照圖。
python -u -m tigerseg.run_fusion --resume --reconstruct
```

預設 batch size 1、workers 2，各模型依序前向。預設所有模型權重留在 GPU；若需進一步降低顯存，可加 `--offload-members`，每次只將當前成員權重搬到 GPU，代價是較慢。CPU 可加 `--device cpu`。不要同時啟動其他佔滿 GPU 的工作。

只執行特定組，或先在 CPU 組裝 checkpoint：

```bash
python -u -m tigerseg.run_fusion --profiles T0_equal_experts --resume --reconstruct
python -u -m tigerseg.run_fusion --assemble-only --resume
```

每組輸出至 `runs/T0_equal_experts/` 等目錄，包含：

- `best.pt`：完整保存所有成員權重、固定基底與融合設定，推論不需再讀原成員 checkpoint。
- `fusion_plan.json`、`members.json`、`checkpoint_provenance.json`：成員 SHA256、種子分組、權重與資料 manifest 來源。
- `evaluation/validation/metrics.json`、`class_coverage.json`：四類 IoU／Dice／precision／recall 與混淆矩陣。
- `evaluation/validation/rois/`、`previews/`、`roi_metrics.csv`：加上 `--reconstruct` 後輸出，ROI 與 patch 混淆矩陣必須一致。

總表為 `runs/comparison_fusion_specialists_v1.json`、同名前綴 `.csv`；`.cases.csv` 對照各 ROI 的融合結果與已有單模型結果，`.status.json` 記錄流程進度。總表的單模型參考列是個別種子的真實推論結果，不把三種子指標平均冒充成種子集成的成績。

`--resume` 只重用計畫、來源權重 SHA256 與已保存融合 checkpoint 均相符的結果；中斷的 Validation 輸出先保留為時間戳備份，再重新推論。若要改權重或成員，請複製 YAML 並修改 `suite_name` 與受影響的 profile/run_name，保留原對照結果。

完成 Validation 比較、固定最終模型後，可使用原 `tigerseg.evaluate` 的 `--split test --final` 入口作最終評估；本節執行器沒有 Test 選項。若之後要訓練可學習的 stacking head，需另外設計 Train 內按病人的交叉預測流程，不能用同份 Validation 訓練融合器並報其驗證成績。

## 16. 四方向完整改善實驗：手動啟動

本節程式已建立，**不會因為匯入或 `--list` 自動開始訓練**。執行器是 `tigerseg.run_fusion_optimization`，設定檔為 `configs/fusion_optimization.yaml`。本次僅做 CPU 診斷與程式測試；新 GPU 正式實驗交由使用者手動啟動。

順序是 `diagnose → postprocess → finetune → oof → gate → report`，對應規劃的 1 → 2 → 4 → 3。沿用官方外部切分；程式沒有 Test 評估選項。

### 一次完整執行

```bash
cd /home/kevin/Desktop/ML_Final
conda activate /home/kevin/Desktop/ML_Final/.conda-final
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1

# 只顯示設定，不建立正式輸出、不使用 GPU。
python -m tigerseg.run_fusion_optimization --list

# 開始完整流程；已有訓練／快取可相符重用。
python -u -m tigerseg.run_fusion_optimization --stage all --resume
```

直接使用 GPU 執行，不檢查其他程序是否占用 GPU，也不因 GPU 忙碌而等待或拒絕啟動；不會停止其他工作。請在可使用 CUDA 的主機終端執行。

中斷後重跑同一行；訓練從 `last.pt` 的模型、optimizer、scheduler、scaler、RNG 與 loader RNG 恢復。每 epoch 儲存一次，不保留未完成 epoch 的進度。參數、資料範圍或來源權重變更時會拒絕重用；新實驗請更換 run_root/cache_root。

### 分階段執行

```bash
python -u -m tigerseg.run_fusion_optimization --stage diagnose --resume
python -u -m tigerseg.run_fusion_optimization --stage postprocess --resume
python -u -m tigerseg.run_fusion_optimization --stage finetune --resume
python -u -m tigerseg.run_fusion_optimization --stage oof --resume
python -u -m tigerseg.run_fusion_optimization --stage gate --resume
python -m tigerseg.run_fusion_optimization --stage report --resume
```

`postprocess` 可自行建立 Validation 快取。`oof` 需要 `finetune` 已完成的專家選擇；`gate` 需要完整 OOF 與單種子 Validation 快取。`report` 可以只用 CPU 更新已完成部分的總表，不會訓練。狀態檔的 `all_stages_complete` 區分完整流程與單一階段完成。

### 實際執行內容

1. **診斷與快取**：四組專家依序推論，S0/S2 先平均三個種子，再保存 FP16 log-probability。快取檢查來源 checkpoint SHA256、資料 manifest、ID 順序與裝置精度；不讀標籤生成機率。診斷另讀 Validation 標籤，產生每 ROI 的混淆矩陣、硬選專家可保留的正確預測數、NLL/Brier/ECE、四類 ECE 與五個指定 ROI 的原位癌熱圖。硬預測覆蓋率是標籤輔助診斷，不是實際模型成績或所有機率融合的理論上界。快取 T2 與舊結果若相差超過 0.05 個百分點會停止比較，先檢查 `diagnostics/parity.json`。
2. **九組後處理**：C0 全部 temperature=1；C1/C2 只將 R 改為 .75/1.5；C3/C4 只將 P1 改為 .75/1.5；B1/B2/B3 只將原位癌分數乘 1.25/1.5/2；CB 比較前兩類各自最佳設定的組合。temperature 在「種子平均後、專家融合前」使用，與舊成員溫度明確區分。所有候選輸出數值與案例結果，最佳方案另封裝完整 checkpoint、重新推論並重建 ROI。
3. **H0/H1/H2 微調**：固定 R best.pt，重新建立 optimizer/scheduler，保留 CE；backbone/head LR=1e-5/1e-4、AdamW wd=.01、batch4、BF16、20 epochs 上限、patience5。H0 沿用 S2 平衡＋負例取樣；H1/H2 分別混入 10%/20% 原位癌困難正例。正例只從 Train 挑選，至少 256 個 GT2 像素，分數為 GT2 上 `mean((argmax!=2)*(1-p2))`；每病人保留正分數前 25%，再加病人機率上限。比例指加上上限之前。三組 seed42 完成後，以替換 R 後的 T2 融合 mIoU 比較；H0 與勝出微調組再測 seed43/44，測試同一起點下的微調隨機性。只有 seed42 替換方案的實際完整推論優於原 T2，才換入後續專家集合。
4. **3-fold OOF**：137 位 Train 病人分成 46/46/45 人；目前分層結果的原位癌病人為 8/7/8，正常腺體為 9/10/9（presence 門檻 64 像素）。每 fold 的 R/S0/S2/P1 都從分類預訓練初始化，只使用 fold 訓練病人；R/S0/S2/P1 固定停在11/17/24/77 epoch，保留80-epoch LR排程，不以 OOF 或官方 Validation 選 epoch。BN 校正、context RGB、取樣統計與挖礦均限制在 fit 病人。S2 必須由該 fold 的 R 產生負例，拒絕全 Train 教師；若換入微調 R，另外增加每 fold 的微調與正例表。共有12次基模型訓練，必要時另加3次微調。OOF 預測完整覆蓋官方 Train，病人不重疊，每個 patch 只作一次 held-out 預測。
5. **OOF 校正與閘門**：先從 OOF Train 以有效像素均勻分布抽100萬次樣本，擬合四個 .5–3 範圍的 scalar temperature；不在 Validation 擬合。另以未加此校正的相同四個單種子專家比較固定 T2 權重、1×1 gate、U-Net gate，避免把額外種子或校正效果混入架構比較。1×1 gate 為20→32→16（1,200參數）；U-Net 為20輸入、32/64/128通道、兩次下採樣、16輸出（477,584參數），ConvBlock 使用兩次3×3Conv/GroupNorm(8)/SiLU。輸入16通道機率＋4通道 entropy；零初始化head使初始輸出等於相同專家集合的固定權重。保留P1僅參與原位癌；權重為`softmax_expert(log(prior)+2*tanh(delta))`。訓練loss=.5CE+.5Dice+.01KL-prior，255排除；AdamW lr3e-4/wd1e-4，batch4/BF16，50 epochs/patience8/cosine，梯度裁切1；35%溫和平衡取樣、病人上限。快取只做同步旋轉翻轉，不做染色增強。先比較兩種gate seed42，勝出架構再做43/44。epoch0基準也納入選模，若學習未改善就保留零修正。快取載入使用 workers=0，避免多執行緒計算後 fork 的相容性問題；原圖基模型訓練使用 workers=2。

原始 Train OOF 機率約28GiB；保留各fold與合併副本後約56GiB，加上Validation快取、來源/輸出權重及續訓狀態，建議預留至少100GiB。12次基模型訓練依舊log線性換算約11.6小時純訓練，額外挖礦、推論、I/O與閘門另計；不保證實際耗時。這是單種子OOF版本；完整對應T2三種子分組的24模型OOF是另一項更昂貴實驗，本入口不自動增加。

### 輸出與解讀

- `runs/fusion_optimization_v1/workflow.status.json`：目前階段、中斷/失敗原因與完成範圍。
- `plans/`、`scopes/`、`folds.json`、`plan.json`：固定設定、患者範圍、資料與來源權重指紋；每次執行另保存程式SHA256。
- `H*_s*/`、`fold*_*/`、`gate_*_s*/`：各訓練run與續訓權重。
- `exports/*/best.pt`：包含基模型與閘門的完整推論checkpoint；`evaluation/validation/`含764張patch、46張ROI、對照圖與指標。
- `comparison.json`：原T2與已重新推論封裝方案的比較。後處理/微調使用多種子專家，gate使用單種子專家，兩者基準分開呈現。
- `postprocess.json`、`finetune.json`、`gates.json`：全部候選數值；`seed_summaries.json`包含獨立種子評估的平均與樣本標準差，不冒充機率集成。
- `patient_bootstrap.json`：按29位病人做1000次成對重抽樣的探索性差值區間；每次先累積混淆矩陣再算mIoU。gate與單種子固定基準比較，其他候選與多種子快取T2比較。
- `output/fusion_optimization_v1/`：快取、熱圖、Train挖礦表、候選案例混淆矩陣與快取精度比對。

目前CPU產生的既有T2分析為 `output/fusion_optimization_v1/t2_cases/index.html`；`cpu_smoke_check.json`只記錄Train診斷樣本的程式檢查，不是新的Validation成績。T2的55.59%與四個單種子專家的固定融合不是同一基準，不能將兩者差值全歸因於gate。

研究依據：本節為本專題適配，非原論文完整重現。[Temperature Scaling](https://proceedings.mlr.press/v70/guo17a.html)、[集成後校正](https://proceedings.neurips.cc/paper_files/paper/2021/hash/a70dc40477bc2adceef4d2c90f47eb82-Abstract.html)、[U-Net](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/)、[Stacking與交叉預測](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)、[困難樣本挖掘](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html)。沒有增加課程外影像或病理分割預訓練權重。
