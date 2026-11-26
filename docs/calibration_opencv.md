# 标定与 OpenCV 易错点（`airdrop_calibration/calibrate.py`）

本文档说明：三步标定流水线（内参 → 画面/遥测时间差 → 手眼外参）的接口与数学条件，以及围绕
OpenCV 5.x 的全部易错点与判据。修改标定逻辑、改 `georef` 外参、或核对 OpenCV API 约束时请先阅读本文档。

---

- **`airdrop_calibration/calibrate.py` = 三步标定流水线**（内参 → 画面/遥测时间差 →
  手眼外参）。代码与合成数据的回归契约见 `tests/test_calibrate.py`；它覆盖整个
  `calibrate()` 输出，包括 `t_bc` 使用尺量值以及独立的 `meta.translation_diagnostic`。
  合成回归之外，离线测试同时比对流式实现与全量参考实现的内参、畸变、旋转、延迟与平移结果；离线对照不替代实机采集验证。
  - **完整采集与内存**：默认逐帧扫描完整索引，首遍只缓存亚像素角点、时间戳、尺寸与像素摘要；内参使用所有有效视图联合求解，第二遍只重读有效视图做相位和 PnP。完整性检查、首遍和第二遍均不保留图像集合。两遍间解码像素发生变化会明确失败。`--max-frames N` 仅用于截取索引前缀调试。
  - **OpenCV 手眼绑定与最低版本要求**：OpenCV 5.0 早期 Python 构建缺失 `cv2.calibrateHandEye`（见官方 [issue #29565](https://github.com/opencv/opencv/issues/29565)），自 `opencv-python>=5.1.0.95` 起已恢复绑定。本工具主旋转外参与平移对表诊断均直接调用 `cv2.calibrateHandEye`，不保留旧自研求解器或静默回退；缺少绑定时显式抛出 `RuntimeError`。
  - **手眼的方程、输入约定与算法选择**：棋盘格固定在 `C = T_world_board`，
    `G = T_world_body`（**遥测**，`R_gripper2base` / `t_gripper2base`）、
    `P = T_cam_board`（**PnP**，`R_target2cam` / `t_target2cam`）、
    `X = T_body_cam = [R_bc | t_bc]`（输出 `R_cam2gripper` / `t_cam2gripper`）。
    由 `G·X·P = C` 得 `A_ij = G_j⁻¹G_i`、`B_ij = P_jP_i⁻¹`，方程 **`A X = X B`**。
    **`G` 必须来自独立的遥测位姿**。
    - 主旋转外参（`run_extrinsics`）仅使用姿态旋转、传入零平移，并限制使用旋转/平移可分离方法（`CALIB_HAND_EYE_PARK`、`CALIB_HAND_EYE_HORAUD`、`CALIB_HAND_EYE_TSAI`），默认采用 **`CALIB_HAND_EYE_PARK`**（李代数可分离解法，噪声稳定性优于 `TSAI` 且不受耦合方法在零平移或大位置噪声下污染旋转的影响），同时在 `meta.extrinsics.methods` 中记录各可分离方法的旋转残差对比。`ANDREFF` 与 `DANIILIDIS` 耦合旋转和平移，不得用于仅旋转模式。
    - `cv2.calibrateHandEye` 在内部枚举全部无序位姿对（复杂度 O(M²)），因此长序列先按累积转角均匀抽样位姿使配对总数不超过 `MAX_MOTION_PAIRS`（默认 2000，对应最多 63 个位姿），在静止段较长时仍优先覆盖有效旋转。
    - OpenCV 本身不会在单轴退化或小激励时统一报错，因此调用前保留最小相对旋转角（`MIN_PAIR_ROTATION_DEG`）、多轴张角（`MIN_AXIS_SPREAD_DEG = 15°`）与平移矩阵满秩检查，并对输出旋转矩阵校验有限性、正交性与右手性（`det ≈ +1`）。
  - **PnP 侧三个易错点（都会给出"重投影残差很小但位姿差 180°"的结果）**：
    - `render_board` 的 `to_board` 必须减一个 `tile`：棋盘格第一个**内角点**在模板像素
      `(tile, tile)` 处，不是 `(0,0)`。少了这个偏移，渲染出的棋盘格整体错**一整格**，
      检测角点落在"板子真实点 +1 格"处，可能造成位姿错误而重投影残差仍然较小；
      用 `pattern_phase_ok` 检查棋盘格相位。
    - `solve_board_poses` 仅接受内角点列数与行数异奇偶的棋盘格；反序会翻转内部格心相位，
      以左上外格为亮格的约定可用单帧黑白对比唯一选向。同奇偶尺寸无法由该相位选向，函数明确报错。
      低对比、有效内部格样本不足或正反序候选不能唯一分开时，该帧返回 `None`。
    - `_base_look_down_pose` 的图像 `v` 轴必须与板子 `+y` **同向**：反过来合成图成了镜像，
      角点标签整体反序。另外 `look_at_board` 的扰动必须
      **旋转矩阵右乘**，不能加在旋转向量上（`|rvec|` 接近 π 时"向量相加"会剧烈跳变）。
  - **`calibrateCamera` 仅接受 float32 输入**：objectPoints 或 imagePoints 为 float64 时会抛出
    `objectPoints should contain vector of vectors of points of type Point3f`（OpenCV 4.x 与 5.0 均执行
    `checkVector(3, CV_32F)` 校验）。由于 `detect_corners` 的 SB 路径返回 float64，
    `run_intrinsics` 须显式转换为 float32 后再调用内参标定
    （`solvePnP` 同时接受 float32/float64；`moments` 仅接受 int32/int64/float32）。
  - **地面标定的平移对表与主旋转/延迟隔离**：主手眼只用四元数旋转，位置异常不会改变 `R_bc` 或 `telemetry_lag`。默认开启的可选平移诊断在可用位置子集上直接调用 `cv2.calibrateHandEye`（默认 `CALIB_HAND_EYE_PARK`）独立求解 SE(3) 手眼外参，并在调用前校验 `(R_a − I)` 矩阵满秩以拒绝单轴等平移不可观测几何；估计值、尺量值、逐轴差、距离差、残差和配对数供人工判断。顶层 `R_bc` 保持主流程结果、`t_bc` 始终写入尺量值；缺少位置或方程秩不足时报告跳过原因。位置诊断不应用可信度判据。CLI 可用 `--no-estimate-translation` 关闭。
  - **配对不能按索引**：遥测 10 Hz、画面 30 Hz，"第 i 条遥测配第 i 帧"是错的。
    用 `align_body_poses` 按帧时刻重采样；地面流程只对四元数做 slerp，平移诊断才内插位置。
    `lag_s` 的符号：`estimate_lag_by_correlation` 的 `lag > 0` 表示"画面滞后"，
    即该帧内容对应的真实时刻比帧的时刻 **早** `lag` 秒 ⇒ 查遥测用 `时刻 − lag_s`
    （`test_align_body_poses_applies_lag_with_the_right_sign`
    验证了该符号约定：`lag·ω` 为恒定偏差，符号错误会导致外参产生系统性姿态偏置）。
  - **时间差必须用"收到帧的时刻"（`received_timestamp`）测，不能用 `capture_timestamp`**：
    索引里两条时间戳都在，`capture_timestamp = received_timestamp − 录制时的 telemetry_lag`
    是录制时**按配置假设**出来的拍摄时刻。拿它去互相关，测出来的是"该假设的残差"——
    **改动录制时的配置会平移这个残差**。所以第 2/3 步统一走 received 轴，标出的
    `telemetry_lag` = **绝对对齐量** `d_video − d_quaternion_reference`（遥测自身的滞后必须一起抵掉：
    运行时在四元数接收参照的 `收到帧时刻 − telemetry_lag` 查询源对齐遥测），可直接回填 `VideoConfig`。
    `meta.time_offset` 里另外给 `lag_baseline_s`（录制时的 lag）、
    `lag_residual_on_capture_axis_s`（capture 轴残差）与 `cross_check_ok`
    （`基准 + 残差 ≈ 绝对量`；只告警不改结果）。
    老素材缺 `received_timestamp` 时 `load_flight_stamps` **显式报错**，不静默退回 capture 轴。
    回归用例：`test_lag_measurement_is_absolute_on_received_axis`、
    `test_flight_index_time_bases_and_missing_received`。
  - **激励要求**：至少要 2 个**不平行**的旋转轴（OpenCV 文档同款要求），
    退化检查阈值 `MIN_AXIS_SPREAD_DEG = 15°`；所有运动对绕同一根轴时解不唯一，
    `run_extrinsics` 会显式报错而不是输出病态解。旋转激励不足时应重新采集，不应放宽门限阈值。
  - `pattern_phase_ok` 发现"整体错格"这类**重投影误差不敏感**的几何错误；符号对比度
    与有效内部格数量都参与方向候选筛选，反相候选不会仅凭绝对对比度通过。
  - **仍未做**：真实素材上的复测（目前只有合成链路验证）；`lag_s` 的实测值需要真实标定采集。
  - **棋盘格渲染**：必须"深底 + 亮格"标准极性，且**模板四周不留边距**——留边距会让
    背景与边格同色、棋盘边界不可辨，`findChessboardCorners` 直接检不出
    （而 `checkChessboard` 仍返回 True，很容易误判成"几何没问题"）。
  - **`cv2.Rodrigues` 方向约定**：其输入为世界到相机的旋转（相机坐标轴按行排列）；构建合成校验数据时应通过已知投影与 `solvePnP` 反解核对，避免手工推导引入转置或符号偏差。

## 源时标参照

合并快照的接收/组装时刻混合了异步字段，属于已确认 bug。生产流程以独立四元数源时标去重，用 `quaternion_received_at` 计算第 2 步姿态时间序列，第 3 步按同一接收参照映射到源时刻分别内插位置和姿态。输出 `meta.time_offset.telemetry_reference=quaternion_received_at` 与 `pose_alignment=source_timestamp_us`。帧始终使用原始 `received_timestamp`，只扣一次绝对标定量；原 `capture_timestamp` 用于残差互核。缺少源时标、跨重启或超过在线插值门限的断流时须重新采集连续片段。该有效对齐量包含四元数链路参照，不是独立测得的绝对视频单向延迟。
