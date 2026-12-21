# PBVS 多色方塊抓取與分類系統（v2 重構與對照實驗架構）

本專案依據重構規格書（v2）設計，採用**非同步感知／控制雙迴路**與**硬體／模擬器 Adapter 解耦架構**，支援 `mock`（純 Python 離線閉迴路驗證）、`isaaclab`（NVIDIA Isaac Lab + DLS `DifferentialIKController`）與 `real`（含人員確認與手眼校正安全鎖之實體機械手臂介面）三種後端共用同一套上層演算法。

- 論文對照與模組歸屬界線請見：[docs/paper_mapping.md](docs/paper_mapping.md)
- 對照實驗結果與重構報告請見：[docs/experiment_report.md](docs/experiment_report.md)

---

## 1. 目錄與核心模組結構

```text
pbvs_project/
├── config.yaml                  # 統一系統參數、7-DoF Panda 限制、相機內外參、紅綠藍目標區與控制參數
├── config.py                    # YAML 載入器、深層覆寫與幾何矩陣建構工具
├── kinematics.py                # 7-DoF Franka Emika Panda Modified-DH 正運動學、解析雅可比與獨立 DLS IK
├── safety_guard.py              # 線/角速度飽和、線/角加速度限制、工作空間邊界、關節極限與逾時看門狗
├── state_buffer.py              # Thread-safe 時間戳狀態緩衝區與 eye-in-hand T_BE(t) 時間對齊插值
├── vision_pipeline.py           # HSV / YOLO-seg / (選用) FoundationPose 感知、基座 Z 軸減 L/2 定位與 90° yaw
├── target_estimator.py          # 靜止目標中位數/低通濾波、離群值剔除、DESCEND 遮擋凍結與超時回退 (及選用 cv_kf)
├── pbvs_controller.py           # 一階線性 (linear) 與非線性 (nonlinear) PBVS 速度控制律 + yaw 對齊
├── task_fsm.py                  # SCAN -> APPROACH -> DESCEND -> GRASP -> LIFT -> MOVE_TO_ZONE -> RELEASE -> VERIFY -> DONE / FAULT
├── system_runner.py             # 同步 (sync) 與非同步雙迴路 (async) 統一執行引擎與遙測紀錄器
├── mock_isaac_env.py            # 支援任意相機外參、方塊 yaw 旋轉、多同色方塊、光照/雜物與下降遮擋之離線模擬器
├── adapters/
│   ├── base.py                  # CameraAdapter / RobotAdapter 抽象介面
│   ├── mock_adapter.py          # Mock 後端封裝
│   ├── isaaclab_adapter.py      # NVIDIA Isaac Lab 相機與 DLS DifferentialIKController 封裝
│   └── real_adapter.py          # 實體手臂安全鎖（人員確認 Token + 獨立手眼校正允差檢查 + 低速限制）
├── experiments/
│   ├── exp1_perception.py       # Exp 1：HSV vs. YOLO 四種光照/雜物條件離線評估
│   ├── exp2_control.py          # Exp 2：linear vs. nonlinear 固定起終點 30 次配對控制評估
│   ├── exp3_system.py           # Exp 3：sync vs. async 控制頻率、抖動與延遲評估
│   ├── exp4_e2e.py              # Exp 4：Baseline vs. Proposed 30 組相同擺位配對端到端評估
│   └── isaaclab_benchmarks.py   # Isaac Lab 物理環境版 Exp 1 ~ Exp 4
├── scripts/
│   ├── prepare_yolo_dataset.py  # 依拍攝場次 (session) 切分 YOLO-seg 資料集並執行 Exp 1 零洩漏檢查
│   ├── train_yolo.py            # YOLO11n-seg / YOLOv8n-seg 訓練腳本（強制 hsv_h=0.0 保護顏色標籤）
│   ├── hand_eye_calibration.py  # 手眼校正求解與獨立未參與校正測試點誤差驗證
│   ├── run_isaaclab.py          # Isaac Lab 場景、模擬橋接與單次執行入口
│   └── rerun_exp34.sh           # 依序重跑 Exp 3、Exp 4（Isaac Lab、保留擺位、Mock）
├── run_benchmark.py             # 統一執行 Exp 1 ~ Exp 4 並輸出 config 快照、原始 JSONL log、CSV 與圖表
└── tests/
    ├── run_all_tests.py         # 相容 pytest 與標準庫之零依賴測試執行器
    ├── test_offline.py          # 基礎定位、控制收斂與狀態機整合測試
    └── test_refactored_v2.py    # v2 傾斜相機 Z_B 修正、遮擋凍結、FAULT 重試、安全鎖與非同步雙迴路測試
```

---

## 2. 本地 Mock 環境快速驗證

```bash
# 1. 執行全套 24 項單元與整合測試
python3 tests/run_all_tests.py

# 2. 執行離線手眼校正與獨立測試點誤差驗證（檢查 <= calib_tolerance_mm）
python3 scripts/hand_eye_calibration.py

# 3. 執行 Exp 1 ~ Exp 4 對照實驗（未安裝 YOLO 權重時，YOLO 欄位依規嚴格留空不偽造）
python3 run_benchmark.py --exp all
```

---

## 3. 工作站（YOLO 訓練與 Isaac Lab）執行流程

一律使用 Isaac Lab 的 venv Python（需另裝 `opencv-python`、`ultralytics`、`pytest`）。以下為 PowerShell：

```powershell
$py = "D:\Projects\IsaacLab\.venv\Scripts\python.exe"

# 1. 訓練 YOLO11n-seg（資料集已在 data/yolo_cubes；沒有實拍影像，需加 --allow-sim-only）
& $py scripts/train_yolo.py --data data/yolo_cubes/dataset.yaml --arch yolo11n-seg.pt `
    --epochs 80 --batch 16 --hsv-h 0.0 --allow-sim-only

# 2. Mock 與 Isaac Lab 對照實驗（輸出到 outputs/benchmarks 與 outputs/benchmarks_isaaclab）
& $py run_benchmark.py --backend mock --exp all
& $py run_benchmark.py --backend isaaclab --exp all

# 3. 單次 Isaac Lab 閉迴路抓取
& $py scripts/run_isaaclab.py --vision yolo --control nonlinear --loop async --headless
```

- 加 `--resume` 可接續中斷的 Exp 4（預設關閉）；改過程式後請先移走舊的 `raw_logs/*.jsonl`，否則會沿用舊結果。
- Exp 1、3、4 量測實際時間，**不要同時執行多個實驗**。
- `--exp4-base-seed 5000` 可改用另一組擺位，請搭配不同的 `--output-root`。
