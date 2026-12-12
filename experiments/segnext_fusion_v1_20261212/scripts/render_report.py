"""Rebuild README and scientific figures from the exported JSON records."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLASSES = ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]


def read(path):
    return json.loads(path.read_text())


def pct(x):
    return "—" if x is None else f"{100 * x:.2f}"


def main():
    rows = read(RESULTS / "all_models.json")
    by = {r["run"]: r for r in rows}
    workflow = RESULTS / "workflow"
    receipt = read(RESULTS / "collection_receipt.json")
    complete = receipt["workflow"].get("all_stages_complete", False)
    gate_rows = read(workflow / "gates.json")
    finetunes = read(workflow / "finetune.json")
    post = read(workflow / "postprocess.json")
    baseline = read(workflow / "gate_baseline.json")
    gate_records = [by[f"gate_{r['kind']}_s{r['seed']}"] for r in gate_rows]
    gate_best = max(gate_records, key=lambda r: r["miou"])
    best = max([by["postprocess_best"], *gate_records, by["oof_calibrated"], by["finetune_best"], by["T2_class_weighted_context"]], key=lambda r: r["miou"])
    original = by["T2_class_weighted_context"]
    comparison_names = ["A_unet_ce", "F_fpn_ce_dice", "R_segnext_small", "S0_segnext_ce_dice", "S2_segnext_hard_negatives",
                        "P1_dualscale_resnet34_context2", "T2_class_weighted_context", "postprocess_best", "gate_pointwise_s42", "gate_unet_s42"]
    comparison_names += [n for n in ["gate_unet_s43", "gate_unet_s44"] if n in by]

    def model_table(selected):
        out = ["| 模型／run | 模型數 | 總參數 M | mIoU % | Macro Dice % | Other IoU % | Invasive IoU % | DCIS IoU % | Gland IoU % |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in selected:
            name = row["run"]
            link = f"[{name}](results/records/{name}/config.json)"
            out.append(f"| {link} | {row['members']} | {row['parameters']/1e6:.3f} | {pct(row['miou'])} | {pct(row['macro_dice'])} | "
                       + " | ".join(pct(row["per_class"][c]["iou"]) for c in CLASSES) + " |")
        return "\n".join(out)

    text = f"""# SegNeXt-S 專家融合與 OOF 第二層模型：v1

這是 RTX 5070 Ti 實驗線的獨立版本，保留訓練／推論程式、完整設定、Validation 數值與可重新產生的比較表。整理時間：{receipt['collected_at']}。本資料夾內的 `tigerseg/` 與 `configs/` 是本版快照，執行時先 `cd` 到本資料夾。

**流程狀態：{'六個階段全部完成' if complete else '尚有階段未完成，請以 workflow.status.json 為準'}。目前 Validation 最佳：`{best['run']}`，mIoU={pct(best['miou'])}%，Macro Dice={pct(best['macro_dice'])}%。** 所有成績均為官方 Validation，尚未進行 Test 推論或 Test 選模。

## 1. 本版結論與比較範圍

- 八成員 T2 融合是主要控制組：R 一個模型、S0 三個種子、S2 三個種子、P1 一個模型。先平均同一專家的種子機率，再按類別融合，不能把八個成員直接等權平均。
- 後處理方案 `postprocess_best` 在 T2 融合分數的 DCIS 類乘 2，再將四類正規化。mIoU 從 {pct(original['miou'])}% 到 {pct(by['postprocess_best']['miou'])}%，差 {(by['postprocess_best']['miou']-original['miou'])*100:+.3f} 個百分點。它沒有新增可訓練參數。
- Gate 的控制組是四個 seed42 專家，快取 mIoU={pct(baseline['miou'])}%。Gate 只有四成員，必須先與此控制組比較；與八成員 T2 的差值同時包含種子數的差異。
- 微調 R 後的融合未超越原 T2，因此 `selected_R.json` 保留原始 R。OOF temperature 校正也沒有超越本版最佳後處理。
- 這是小規模 Validation 上的探索性比較，包含多次選模。多種子標準差與病人成對 bootstrap 會一併列出，不能將小幅提升直接宣稱為穩定的泛化增益或競賽排名。

## 2. 資料與評估定義

| 官方切分 | 病人 | ROI | 512×512 patches | 用途 |
|---|---:|---:|---:|---|
| Train | 137 | 199 | 3583 | 基模型訓練、Train 困難例挖礦、OOF 擬合 |
| Validation | 29 | 46 | 764 | 模型／epoch／融合方案選擇與本報告評估 |
| Test | 29 | 43 | 766 | 封存，尚未推論 |

類別：0=其他、1=侵襲性腫瘤、2=原位癌（DCIS）、3=正常腺體、255=忽略。Mask 保留整數類別值。Train 有效像素比例為 62.82%、33.09%、3.28%、0.80%。Validation 的 DCIS 與正常腺體各只來自7位病人（presence≥64像素），所以少數病例會影響分數。資料指紋見 [dataset_protocol.json](results/dataset_protocol.json)。OOF 只在官方 Train 內分 fold，官方三份切分沒有重切。

先累積全部有效像素的 4×4 confusion matrix，再算 `IoU_c=TP/(TP+FP+FN)`、`Dice_c=2TP/(2TP+FP+FN)`，四類等權平均得到 mIoU／Macro Dice。Pixel accuracy 僅作補充。不能以每個 patch 的 mIoU 平均替代此定義，也不能以不同硬體／訓練排程的其他實驗線做純架構消融。JSON／CSV 採 0–1，本文表格採百分比。ROI 重建會驗證 ROI 累積混淆矩陣與 patch 完全一致。

## 3. 主要模型、參數量與成績

{model_table([by[n] for n in comparison_names])}

![Validation mIoU comparison](figures/validation_comparison.png)

![Per-class IoU comparison](figures/per_class_iou.png)

參數量為實際建構 PyTorch 模型後的 `sum(p.numel())`，包含凍結專家參數、不含 buffers；總參數量不代表推論期間同時占用的顯存。精確整數與計算用設定見 [parameter_counts.json](results/parameter_counts.json)。表格中的 gate 總參數包含四個基模型。

四成員U-Net gate比八成員T2少約37.7%部署參數；本版最佳gate `{gate_best['run']}` 的mIoU為{pct(gate_best['miou'])}%，與最佳DCIS×2方案差{(gate_best['miou']-by['postprocess_best']['miou'])*100:+.3f}個百分點。Gate另需12次OOF基模型訓練與大量快取，因此部署參數較少不代表整體訓練成本較低。本版沒有獨立latency benchmark，不能僅依參數量宣稱同等比例的速度提升。

### 基模型訓練設定

| 項目 | A：U-Net CE baseline | R：SegNeXt-S | S0：SegNeXt-S CE/Dice | S2：CE/Dice＋困難負例 | P1：雙尺度 U-Net |
|---|---|---|---|---|---|
| Encoder | ResNet34 | MSCAN-S | MSCAN-S | MSCAN-S | 兩個 ResNet34 |
| Decoder | U-Net | LightHamHead，256 channels | 同 R | 同 R | 兩個 U-Net decoder＋中心對齊特徵融合 |
| 分類預訓練 | ImageNet | ImageNet | ImageNet | ImageNet | ImageNet |
| 輸入 | RGB 512² | RGB 512² | RGB 512² | RGB 512² | 中心 RGB 512²＋1024² 周圍 RGB 縮至 512² |
| Loss | CE | CE | 0.5CE＋0.5Dice | 0.5CE＋0.5Dice | 0.5CE＋0.5Dice |
| Batch | 4 | 4 | 4 | 4 | 2 |
| Optimizer | AdamW | AdamW | AdamW | AdamW | AdamW |
| Encoder／head LR | 1e-4／1e-4 | 6e-5／6e-4 | 6e-5／6e-4 | 6e-5／6e-4 | 1e-4／1e-4 |
| Weight decay | 1e-4 | .01 | .01 | .01 | 1e-4 |
| Scheduler | cosine | poly，power=1 | poly，power=1 | poly，power=1 | cosine |
| 上限／patience | 80／15 | 80／15 | 80／15 | 80／15 | 80／15 |
| Seed42 最佳 epoch | {by['A_unet_ce']['best_training_epoch']} | {by['R_segnext_small']['best_training_epoch']} | {by['S0_segnext_ce_dice']['best_training_epoch']} | {by['S2_segnext_hard_negatives']['best_training_epoch']} | {by['P1_dualscale_resnet34_context2']['best_training_epoch']} |
| 取樣 | uniform | uniform | uniform | patient_mixed | uniform |

共同設定：512×512、ImageNet mean/std、BF16（損失與關鍵 NMF 計算保持 FP32），Train 隨機水平／垂直翻轉、90°旋轉及 ColorJitter（brightness/contrast/saturation=.1，hue=.02）；此表各模型沒有額外 H&E stain augmentation。R/S0/S2 以 Train 影像校正 encoder BN，不讀 Validation／Test。Dice 只平均該 batch 有真值的類別，CE 仍會處罰缺席類的誤報；255 不參與兩者。

S2 使用 35% 溫和類別平衡混合、15% Train 困難負例混合、每病人機率上限 2/N。類別 presence 至少64像素，負例至少1024個 Other 像素，每病人取前25%。R 是固定 Train 挖礦教師；S2 基模型本身由分類預訓練開始，沒有用 R 分割權重初始化。精確混合及上限順序以 [refinement_sampling.py](tigerseg/refinement_sampling.py) 為準。

P1 是 HookNet 啟發的雙分支中心對齊特徵融合，並非完整官方 HookNet。SegNeXt 是原始 MSCAN backbone＋本地 LightHamHead 適配：FP32 NMF rank16，Train 6輪、eval 7輪更新，eval basis 固定；不是宣稱原論文完整訓練流程的成績。

## 4. T2 融合與後處理

設 `p[e,s,c]` 為專家 e、種子 s 對類別 c 的 softmax 機率，先對 s 平均得到 `p[e,c]`。T2 的類別權重如下，每欄合計1：

| 專家 | Other | Invasive | DCIS | Gland | 成員 seeds |
|---|---:|---:|---:|---:|---|
| R | .4 | .3 | .420 | .1 | 42 |
| S0 | .4 | .2 | .105 | .7 | 42/43/44 |
| S2 | .2 | .5 | .175 | .2 | 42/43/44 |
| P1 | 0 | 0 | .300 | 0 | 42 |

這些是固定的專家權重假設，不是以最佳化演算法擬合出的最優權重。選擇這種分工的依據是：R保留較好的DCIS辨識；S0的正常腺體IoU由R的{pct(by['R_segnext_small']['per_class']['normal_glands']['iou'])}%升至{pct(by['S0_segnext_ce_dice']['per_class']['normal_glands']['iou'])}%（seed42）；P1的DCIS IoU有30.92%，但正常腺體僅1.91%，因此只讓P1參與DCIS。S2提供取樣與困難負例造成的互補。這些單模型優勢不能保證融合後每類都提升，仍必須看完整四類競爭的結果。

`score[c]=sum_e(w[e,c]*p[e,c])`；後處理先乘 class bias，再跨四類正規化並 argmax。溫度是在「種子平均後、專家融合前」對 `log(p)/T` 做 softmax。`postprocess_best` 的四個 T 都是1，class bias=[1,1,2,1]。不使用推論 TTA。設定與 checkpoint 來源雜湊見 [export_plan.json](results/records/postprocess_best/export_plan.json)。

| 後處理候選 | R temperature | P1 temperature | DCIS multiplier | 快取 mIoU % |
|---|---:|---:|---:|---:|
"""
    for r in post:
        text += f"| {r['name']} | {r['temperatures'][0]} | {r['temperatures'][3]} | {r['bias']} | {pct(r['metrics']['miou'])} |\n"
    pp = by["postprocess_best"]
    text += f"""
九組候選共用同一份 FP16 log-probability 快取；勝出方案另用凍結完整 checkpoint 從原圖重新推論，正式 mIoU={pct(pp['miou'])}%。小數末位可因快取精度不同而變動。

| 指標 | 原 T2 | DCIS ×2 |
|---|---:|---:|
| DCIS precision % | {pct(original['dcis_precision'])} | {pct(pp['dcis_precision'])} |
| DCIS recall % | {pct(original['dcis_recall'])} | {pct(pp['dcis_recall'])} |
| DCIS IoU % | {pct(original['per_class']['in_situ_carcinoma']['iou'])} | {pct(pp['per_class']['in_situ_carcinoma']['iou'])} |
| Gland IoU % | {pct(original['per_class']['normal_glands']['iou'])} | {pct(pp['per_class']['normal_glands']['iou'])} |

它抓回更多原位癌，也增加誤報並犧牲部分正常腺體表現；不能只看 DCIS recall 宣稱全面改善。

![Row-normalized confusion matrices](figures/confusion_comparison.png)

## 5. Train 困難正例微調

H0/H1/H2 都由 R 的最佳分割 checkpoint 初始化，重新建立 optimizer／scheduler，固定 CE，保留 S2 的平衡與負例取樣。只改困難正例混合比例 alpha=0/.1/.2。AdamW、encoder/head LR=1e-5/1e-4、wd=.01、cosine、batch4、BF16、最多20 epochs、patience5，不再次校正 BN。

正例只從 Train 挖礦：至少256個 GT DCIS 像素，分數為 `mean((argmax!=2)*(1-p2))`（僅 GT2 區域），每病人保留正分數前25%，再施加病人機率上限。這不是從 Validation 錯例回灌訓練。

| 方案 | alpha | seed | 替換 R 後的融合 mIoU % |
|---|---:|---:|---:|
"""
    for r in finetunes:
        text += f"| H{r['variant']} | {r['alpha']} | {r['seed']} | {pct(r['fusion_metrics']['miou'])} |\n"
    text += """
以上是「微調模型替換 R 後，與原 S0/S2/P1 融合」的成績，並非 H 模型單獨成績。先比較 seed42 三組，再對 H0 與勝出微調組 H2 做43/44；整體仍低於原 T2，所以後續 gate 保留原始 R。

## 6. 3-fold OOF 與第二層模型

137位 Train 病人分成46/46/45，Train DCIS病人為8/7/8、正常腺體病人9/10/9（presence≥64像素）。每個 patch 只出現在一個 held-out fold，禁止同病人出現在該教師的 fit 集。每 fold 各訓練 R/S0/S2/P1 共12個模型；由 ImageNet 分類預訓練初始化，不用全 Train 分割教師初始化。S2 由該 fold 的 R 挖負例，context RGB、BN統計及取樣統計都限制在 fit 病人。

固定停止 epoch：R=11、S0=17、S2=24、P1=77；scheduler horizon仍為80，不以 held-out 或官方 Validation 選這12次訓練的 epoch。每 fold 的固定輪次使用 `best.pt` 封裝該停止點，這裡的 best 不是依 OOF 分數挑出。OOF 用完整3583張 Train patch，不讀 Test。

獨立 temperature 實驗：從 OOF Train 抽100萬個有效像素，LBFGS擬合4個 scalar T，範圍 .5–3；不在 Validation 擬合。這不是 gate 實驗的輸入校正。數值見 [oof_temperatures.json](results/workflow/oof_temperatures.json)。

### 明確的 gate 架構

輸入為四專家的4類機率（16 channels）＋每專家 normalized entropy（4 channels），合計20 channels；輸出每像素4專家×4類共16個權重修正。輸入只有專家預測，真值只用在 OOF Train loss。

| Gate | 層與通道 | 新增可訓練參數 | 含4個凍結專家的總參數 |
|---|---|---:|---:|
| Pointwise | 1×1 Conv20→32、SiLU、1×1 Conv32→16 | 1,200 | 90,564,448 |
| 小型 U-Net | Encoder20→32→64→128；兩次AvgPool2；bilinear上採樣＋skip；decoder192→64、96→32；head32→16 | 477,584 | 91,040,832 |

U-Net 每個 block 是兩次3×3 Conv（bias=False）＋GroupNorm(8)＋SiLU。`w=softmax_expert(log(prior)+2*tanh(delta))`；prior=0的P1非DCIS欄位始終遮罩。Head零初始化，epoch0等於相同四專家的固定T2權重。

P1的非DCIS「輸出融合權重」為0；P1的四類機率與entropy仍是gate輸入，能經由R/S0/S2的權重間接影響其他類別。

訓練：基模型完全凍結、batch4、AdamW lr3e-4/wd1e-4、cosine、50 epochs/patience8、BF16、grad clip1；loss=.5CE+.5Dice+.01KL(prior)，255排除；35%溫和平衡取樣、病人上限2/N；快取只做同步旋轉翻轉，不做染色增強。資料載入workers=0。用官方 Validation 選 gate epoch；epoch0也可勝出。先兩架構seed42，較佳架構再訓練43/44。

| Gate | seed | 最佳 epoch | 訓練至 epoch | 完整 checkpoint Validation mIoU % |
|---|---:|---:|---:|---:|
"""
    for r in gate_rows:
        name = f"gate_{r['kind']}_s{r['seed']}"
        history = read(workflow / name / "history.json")
        best_history = max(history, key=lambda h: h["validation_miou"])
        epoch = 0 if baseline["miou"] >= best_history["validation_miou"] else best_history["epoch"]
        text += f"| {r['kind']} | {r['seed']} | {epoch} | {history[-1]['epoch']} | {pct(r['metrics']['miou'])} |\n"
    text += "\n四專家固定 baseline 的快取 mIoU=" + pct(baseline["miou"]) + "% 。上表列完整checkpoint的原圖重新推論成績，不能將其他版本的單模型最佳分數當作這個baseline。封裝後evaluation metrics中的epoch=0是融合封裝的metadata，不表示基模型或gate沒有訓練；實際gate最佳輪次見上表與原始history。小gate仍需反覆讀取約28GiB的OOF輸入，總耗時包含快取I/O，不能只按參數量推估。\n"
    text += "\n![Gate Validation training curves](figures/gate_training_curves.png)\n"
    temperatures = read(workflow / "oof_temperatures.json")["temperatures"]
    text += "\nOOF擬合的T（R/S0/S2/P1）=" + "/".join(f"{t:.6f}" for t in temperatures) + "；LBFGS lr=.25、max_iter=50、strong_wolfe。四個scalar儲存在設定，不計入PyTorch神經網路參數量；它們仍是擬合得到的校正參數。\n"
    calibration_path = RESULTS / "diagnostics/oof_calibration/metrics.json"
    if calibration_path.exists():
        text += "\n### 機率校正與分割分數\n\n以下都來自共同FP16機率快取的有效像素。NLL、Brier與ECE越低越好；ECE使用15個等寬bins，另列DCIS classwise ECE。溫度校正應與相同四成員比較：其mIoU提升約0.48個百分點，且信心校正改善。Gate則可能提高mIoU而使NLL／ECE變差，兩個目標並不相同。\n\n| 方法 | 成員 | mIoU % | NLL | Brier | ECE % | DCIS ECE % |\n|---|---:|---:|---:|---:|---:|---:|\n"
        definitions = [("Fixed baseline",4,"gate_baseline"),("OOF temperatures",4,"oof_calibration"),
                       ("U-Net gate s42",4,"gates/unet_s42"),("U-Net gate s43",4,"gates/unet_s43"),
                       ("U-Net gate s44",4,"gates/unet_s44"),("T2",8,"postprocess/C0"),("T2 DCIS×2",8,"postprocess/B3")]
        for label,members,folder in definitions:
            p = RESULTS / "diagnostics" / folder / "metrics.json"
            if p.exists():
                r=read(p)
                text += f"| {label} | {members} | {pct(r['miou'])} | {r['nll']:.4f} | {r['brier']:.4f} | {pct(r['ece'])} | {pct(r['classwise_ece']['in_situ_carcinoma'])} |\n"
    case_path = RESULTS / "case_comparison.json"
    if case_path.exists():
        cases = read(case_path)
        text += f"\n### 指定案例與來源差異\n\n以下直接由完整推論保存的 ROI PNG 與官方 Validation 標籤計算，並核對加總混淆矩陣，沒有使用快取近似。\n\n| ROI | T2 DCIS recall % | DCIS×2 recall % | {gate_best['run']} DCIS recall % |\n|---|---:|---:|---:|\n"
        for rid in ["roi_0160","roi_0194","roi_0153","roi_0230"]:
            values = [cases["cases"][n][rid]["dcis_recall"] for n in ["T2_class_weighted_context","postprocess_best",gate_best["run"]]]
            text += f"| {rid} | " + " | ".join(pct(v) for v in values) + " |\n"
        text += f"\nDCIS×2能救回 roi_0160 的部分漏判，但 roi_0153 仍完全漏判；roi_0194 的改善也有限，說明單純調整競爭分數仍受專家本身能力限制。\n\n| 來源 | T2 mIoU % | DCIS×2 mIoU % | {gate_best['run']} mIoU % |\n|---|---:|---:|---:|\n"
        for source in ["TCGA","RUMC","JB"]:
            values = [cases["per_source"][n][source]["miou"] for n in ["T2_class_weighted_context","postprocess_best",gate_best["run"]]]
            text += f"| {source} | " + " | ".join(pct(v) for v in values) + " |\n"
        text += "\n各來源的類別／病例組成不同，這些差異不能直接歸因於染色；來源內的mIoU若有完全缺席類別，仍沿用指標程式的null排除規則。單ROI若新增少量缺席類的誤報，該類會從null變成IoU=0，改變macro平均的分母，可能出現很大的ROI mIoU降幅；逐案例應連同每類IoU與混淆矩陣閱讀，不用ROI mIoU平均取代全split指標。完整案例見 [case_comparison.json](results/case_comparison.json)。\n"

    text += """
## 7. 多種子與不確定性

下表的 mean±sample std 是各 seed 獨立評估的平均與樣本標準差（ddof=1），不是把多個 gate 機率再集成。H 的數值是替換 R 後的融合。

S0/S2 的三種子是基模型獨立訓練；H 的種子固定同一個 R 起始checkpoint；gate 的種子固定同一組OOF fold與凍結專家，只改gate初始化、取樣與增強隨機性。因此gate標準差是給定這組專家／fold之後的變異，沒有涵蓋整個OOF系統重訓的變異。OOF專家只看2/3 Train，部署專家看完整Train，兩者信心分布也可能不同；這是此版stacking的限制。

| 系列 | seeds | mIoU mean % | sample std（百分點） |
|---|---|---:|---:|
"""
    old = read(RESULTS / "comparison_seeds_S0_vs_S2.json")
    for name in ["S0", "S2"]:
        values = [r["miou"] for r in old[name]["records"]]
        text += f"| {name} 單模型 | 42/43/44 | {pct(statistics.mean(values))} | {100*statistics.stdev(values):.3f} |\n"
    summaries_path = workflow / "seed_summaries.json"
    if summaries_path.exists():
        for r in read(summaries_path):
            if len(r["seeds"]) < 2:
                continue
            name = ("H" if r["family"] == "finetune.json" else "gate ") + str(r["variant"])
            text += f"| {name} | {'/'.join(map(str,r['seeds']))} | {pct(r['mean_miou'])} | {100*r['sample_std_miou']:.3f} |\n"
    text += "\nS2雖有較高的seed42單次最佳分數，其三種子平均並沒有超過S0；因此本版把S2當成互補專家，不宣稱困難負例取樣已穩定提高整體mIoU。R只有seed42，不能把S0/S2的三種子平均與R單次差值當作已完成的配對多種子消融。\n"
    boot_path = workflow / "patient_bootstrap.json"
    if boot_path.exists():
        text += "\n病人成對 bootstrap：29位病人重抽1000次，先加總各病人混淆矩陣再算mIoU差；區間是探索性95%百分位區間，沒有多重比較校正。以下範例完整數值見 [patient_bootstrap.json](results/workflow/patient_bootstrap.json)。\n\n| 候選 | 參考控制組 | 差值區間（百分點） |\n|---|---|---:|\n"
        for r in read(boot_path):
            if r["candidate"] == "postprocess/B3" or r["candidate"].startswith("gates/"):
                a,b = r["paired_patient_bootstrap_delta_pp_95pct"]
                text += f"| {r['candidate']} | {r['reference']} | [{a:+.3f}, {b:+.3f}] |\n"
        best_bias = next((r for r in read(boot_path) if r["candidate"] == "postprocess/B3"), None)
        if best_bias:
            a,b = best_bias["paired_patient_bootstrap_delta_pp_95pct"]
            if a <= 0 <= b:
                text += "\n最佳後處理B3相對T2的區間包含0，故本版只能稱為觀察到Validation最佳，不能宣稱已證實穩定優於T2。\n"
    text += """
## 8. 全部本地已完成模型

下表保留本實驗線所有已完成官方Validation數值，不混入 smoke／overfit。不同模型的loss、排程、初始化與訓練成本不同，所以這是實驗總表，不是全都只改一個變因的公平架構排名。M/N/P為本地方法適配，並非原論文官方完整實作。K/L設定有提供但沒有已完成結果，所以不虛構分數。

""" + model_table(rows) + """

Repository 根目錄既有的 B1/B2/B3 是另一條訓練實驗線（Apple MPS、10epochs、batch8、lr3e-4等）。本資料夾的 A/B/C 代號與其不同，保留原根目錄報告，不將兩者當成同一控制實驗。本文所有表格數值由本資料夾的原始JSON產生。

## 9. 環境與執行

已用 Linux、RTX5070Ti 16GB、Python3.12、PyTorch2.9.1+cu128、torchvision0.24.1+cu128、SMP0.5.0、timm1.0.31。版本詳見 [requirements-lock.txt](requirements-lock.txt)。

```bash
cd experiments/segnext_fusion_v1_20261212
conda env create -p .conda-final -f environment.yml
conda activate "$PWD/.conda-final"
# 將課程解壓後的兩個資料包放在 Tiger/，或建立指向原資料位置的連結。
ln -s /absolute/path/to/Tiger Tiger
python -m tigerseg.check_env
python -m tigerseg.check_data

# 首次先取得官方 ImageNet 分類權重，之後再啟用離線模式。
python -m tigerseg.prepare_weights --configs configs/R_segnext_small.yaml configs/P1_dualscale_resnet34_context2.yaml
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1

# 單一 baseline／主模型訓練
python -u -m tigerseg.train --config configs/A_unet_ce.yaml
python -u -m tigerseg.train --config configs/R_segnext_small.yaml
# S2 前先產生 Train 負例表
python -u -m tigerseg.mine_hard_negatives --checkpoint runs/R_segnext_small/best.pt --output output/hard_negatives/R_segnext_small_train_v1.json --kind negative
python -u -m tigerseg.run_seed_comparison
python -u -m tigerseg.train --config configs/P1_dualscale_resnet34_context2.yaml
# 建立 T0/T1/T2 並輸出 Validation / ROI
python -u -m tigerseg.run_fusion --resume --reconstruct
# 本版完整六階段；相同設定可續跑
python -u -m tigerseg.run_fusion_optimization --stage all --resume

# 只重新評估已保存的本版最佳後處理模型（預設輸出位置必須尚不存在）
python -u -m tigerseg.evaluate --checkpoint runs/fusion_optimization_v1/exports/postprocess_best/best.pt --split validation --batch-size 1 --workers 0 --reconstruct
python -m pytest -q
```

GPU 執行器直接開始，不偵測其他GPU程序、不停止其他工作。CUDA不可用會報錯；同一專案仍有流程鎖避免重複執行。資料指紋、患者範圍、checkpoint SHA、恢復時設定一致性與Test保護保留。

完整流程包含12次OOF基模型訓練，需準備約100GiB以上的快取／權重空間。Git僅保存程式與小型結果；原圖、mmap快取、Conda環境及大型`.pt`未上傳。原本機的新資料夾另保存本版已選定最佳模型於 `local_artifacts/checkpoints/selected_model.pt`，其來源、大小與SHA見 `results/selected_model.json`；此checkpoint是自含所有成員的完整模型，但被Git忽略。從GitHub下載者仍需另取得checkpoint，或依上述步驟重新訓練。原工作區所有候選權重位於 `runs/fusion_optimization_v1/exports/<run>/best.pt`；成員路徑與SHA可在 `results/records/<run>/export_plan.json` 查到，SHA只保證檔案身分，不能替代檔案本身。

本版seed42 U-Net gate曾在封裝後的評估子程序退出（exit1，舊執行沒有保存底層traceback）。本次以workers=0成功完成764patch＋46ROI，並將後續封裝評估統一改成workers=0；沒有足夠證據將舊錯誤歸因於OOM。完整模型與快取分數已核對。報告／續訓保留原checkpoint，不重新訓練已完成模型。

### 重新整理數值

```bash
# 在仍保存完整 runs/ 的原工作區匯出；不啟動訓練
python scripts/collect_results.py --source /absolute/path/to/ML_Final
python scripts/compare_cases.py --source /absolute/path/to/ML_Final
python scripts/freeze_selected.py --source /absolute/path/to/ML_Final
python scripts/check_frozen.py  # 需本機checkpoint與Tiger資料；CPU單張載入檢查，不是新分數
python scripts/render_report.py
python scripts/verify_bundle.py
```

## 10. 檔案索引與來源

- `tigerseg/`：模型、取樣、OOF、gate、訓練與推論程式；`tests/`：實際驗證。
- `configs/`：各實驗設定；`results/records/`：各模型完整設定、指標、歷程、ROI指標與來源指紋。
- `results/all_models.csv`、`all_models.json`：可讀取比較表（0–1）；`results/workflow/`：全部後處理、微調、fold、gate、多種子與bootstrap結果。
- `figures/`：以結果JSON產生的靜態科學圖，沒有重新估計數值。
- `results/verification.json`：獨立程式測試記錄；`standalone_smoke.json`：凍結模型的CPU載入／前向檢查，與正式Validation分數分開。
- `results/pretraining/`：ImageNet權重來源與既有驗證紀錄；`environment_original.json`：原始主機環境檢查紀錄。
- `IMPLEMENTATION_GUIDE.md`：原程式詳細操作說明；`references/SOURCES.txt` 與 `tigerseg/vendor/*/LICENSE`：研究／工具來源與第三方授權。

SegNeXt：[官方實作](https://github.com/Visual-Attention-Network/SegNeXt)（Apache-2.0）；SMP：[官方程式](https://github.com/qubvel-org/segmentation_models.pytorch)（MIT）；雙尺度靈感：[HookNet](https://github.com/DIAGNijmegen/pathology-hooknet)。原始挑戰與課程四類／固定切分的任務不同，本版分數不是TIGER官方排行榜成績。只使用課程影像與ImageNet分類預訓練，不使用外部病理影像或TIGER分割預訓練。完整引用與適配差異在 `references/`。
"""
    (ROOT / "README.md").write_text(text)
    figures(by)


def figures(by):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["A_unet_ce", "F_fpn_ce_dice", "R_segnext_small", "S0_segnext_ce_dice", "S2_segnext_hard_negatives",
             "T2_class_weighted_context", "postprocess_best", "gate_pointwise_s42", "gate_unet_s42"]
    labels = ["A U-Net CE", "F FPN", "R SegNeXt-S", "S0 seed42", "S2 seed42", "T2 (8 members)", "T2 DCIS x2", "Pointwise gate s42", "U-Net gate s42"]
    if "gate_unet_s44" in by:
        names.append("gate_unet_s44");labels.append("U-Net gate s44")
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9,5.5), layout="constrained")
    values = [100*by[n]["miou"] for n in names]
    bars = ax.barh(labels, values, color=["#7892a2"]*6+["#c16a20"]+["#4a8b77"]*(len(names)-7))
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_xlim(0, max(values)+6);ax.invert_yaxis();ax.set_xlabel("Validation pooled mIoU (%)")
    ax.set_title("Four-class pathology segmentation | fixed official Validation")
    fig.savefig(output/"validation_comparison.png",dpi=160);plt.close(fig)
    names = ["R_segnext_small", "P1_dualscale_resnet34_context2", "T2_class_weighted_context", "postprocess_best", "gate_unet_s42"]
    if "gate_unet_s44" in by: names.append("gate_unet_s44")
    fig, ax = plt.subplots(figsize=(8,4.5),layout="constrained")
    image = [[100*by[n]["per_class"][c]["iou"] for c in CLASSES] for n in names]
    ax.imshow(image,vmin=0,vmax=85,cmap="Blues")
    ax.set_xticks(range(4),["Other","Invasive","DCIS","Normal gland"])
    ax.set_yticks(range(len(names)),["R", "P1 context", "T2", "T2 DCIS x2", "U-Net gate s42", "U-Net gate s44"][:len(names)])
    for i,row in enumerate(image):
        for j,value in enumerate(row):ax.text(j,i,f"{value:.2f}",ha="center",va="center",color="white" if value>50 else "black")
    ax.set_title("Per-class IoU (%) | pooled valid pixels")
    fig.savefig(output/"per_class_iou.png",dpi=160);plt.close(fig)
    import numpy as np
    fig, axes = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    for ax,name,title in zip(axes,["T2_class_weighted_context","postprocess_best"],["T2 (8 members)","T2 + DCIS x2"]):
        path = RESULTS / "records" / name / "evaluation/validation/metrics.json"
        cm = np.array(read(path)["confusion_matrix"],dtype=float)
        values = 100*cm/cm.sum(1,keepdims=True)
        ax.imshow(values,vmin=0,vmax=100,cmap="Blues")
        ax.set_xticks(range(4),["Other","Invasive","DCIS","Gland"],rotation=25)
        ax.set_yticks(range(4),["Other","Invasive","DCIS","Gland"])
        ax.set_xlabel("Predicted class");ax.set_ylabel("True class");ax.set_title(title)
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{values[i,j]:.1f}%",ha="center",va="center",color="white" if values[i,j]>50 else "black")
    fig.suptitle("Validation confusion | each true-class row sums to 100%")
    fig.savefig(output/"confusion_comparison.png",dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,4.4),layout="constrained")
    for path in sorted((RESULTS/"workflow").glob("gate_*_s*/history.json")):
        history = read(path)
        ax.plot([r["epoch"] for r in history],[100*r["validation_miou"] for r in history],label=path.parent.name,linewidth=1.6)
    control=read(RESULTS/"workflow/gate_baseline.json")["miou"]*100
    ax.axhline(control,linestyle="--",color="black",label="4-member fixed baseline")
    ax.set_xlabel("Epoch");ax.set_ylabel("Cached Validation mIoU (%)")
    ax.set_title("Gate selection retains the best epoch, including epoch 0")
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2)
    fig.savefig(output/"gate_training_curves.png",dpi=160);plt.close(fig)


if __name__ == "__main__":
    main()
