# 策略清单（checkpoints/）

`checkpoints/final/` 是每个任务最终留下的 ckpt，`checkpoints/warmstart/` 是它们热启动用的起点。
每个目录里有：

- `model_N.pt`
- `params/{env,agent}.yaml`：训练时 dump 的完整配置
- `SOURCE.txt`：原始 run 路径和 md5
- `train.sh`：用 `tools/repro_cmd.py` 从 params 生成的复现命令

部署名和 onnx md5 以 go2w 仓库的 `src/control/go2w_deploy/policies.md` 为准，这里只列对应关系。

## 复现

```bash
bash checkpoints/final/trig_sp31_18696/train.sh                      # 原样复现
bash checkpoints/final/trig_sp31_18696/train.sh --env.scene.num-envs 64 --agent.max-iterations 2   # 冒烟
```

`train.sh` 会先把父 ckpt 拷到 `logs/rsl_rl/<exp>/warm_<父>/`，再用同样的覆盖参数热启动。flat→rough 时用 `tools/warmstart_ckpt.py` 转换：57 维输入扩成 342 维，新增列置零。

12-03 在 1.23 上，22 个 `train.sh` 各跑了 2 iter，然后用 `repro_cmd.py --check` 和原 params 比对，全部一致。
例外有三类：

- 冒烟时改的轮数和环境数。
- 训练之后代码里新加的设置。`train.sh` 顶部注释列出了它们，默认值就是旧行为；新加的奖励项一律关成 0。
- `fb_low_m22_6650`：当时接触传感器的 `history_length` 是 0，现在代码里是 4，命令行改不回去，所以不是严格复现。

重新生成命令：

```bash
python tools/repro_cmd.py <ckpt_dir> <task> [--parent checkpoints/warmstart/X [--convert]]
```

## final/

任务名省略前缀 `Playground-Velocity-`。G = `Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise-Lift-ToeR-HipZone0-Straight`。

| 目录 | 任务 | 热启动自 | 部署名（go2w）/ 真机情况 |
|---|---|---|---|
| fb_low_m22_6650 | Flat-…-IsaacObs-Yaw2-FB-Low-M22 | warmstart/fb_low_m22_init_5997 | mjlab_go2w_fb_low_m22 (b4738412)，11-11 前开机自启 |
| cmd_m22_3999 | Flat-…-IsaacObs-Cmd-M22 | 从零 | mjlab_go2w_cmd_m22 (a0d13fbe) |
| dgv2_m22_w02_7999 | Flat-…-IsaacObs-Cmd-Dgv2-M22 | 从零 | mjlab_go2w_dgv2_m22_scratch_w02_7999 (0801d563)，11-11 起扩展坞开机自启 |
| dgv2_m22_lownoise_ht0003_7999 | Flat-…-Cmd-Dgv2-M22-LowNoise | 从零 | mjlab_go2w_dgv2_m22_lownoise_ht0003_7999 (169fa488)，11-17 新狗体感不抖 |
| rough_straight_h6_11800 | Rough-Straight-H6-Unitree-Go2W | warmstart/dgv2_m22_w05_a8ea1db_7999 | mjlab_go2w_rough_straight_h6_11800 (603987be) |
| rough_en5e4_10100 | Rough-Straight-H6-LowNoise-Ht0003-Unitree-Go2W | warmstart/flat_en5e4_7999（转换） | 融合包 fused_en5e4_10100_climb8500 的主策略 (4ec6dc98) |
| hipzone_cyl_10000 | …-Ht0003-HipZone-Unitree-Go2W | warmstart/flat_en5e4_7999（转换） | mjlab_go2w_hipzone_cyl_10000 (dddc9b83) |
| hipzone_mesh_9600 | …-Ht0003-HipZone-HullWheel-Unitree-Go2W | 同上 | mjlab_go2w_hipzone_mesh_9600 (017ed428) |
| hipzone0_cyl_11000 | …-Ht0003-HipZone0-Unitree-Go2W | 同上 | mjlab_go2w_hipzone0_cyl_11000 (c4be0622)，融合包 fused_hipzone0_cyl_11000_climb8500 |
| hipzone0_mesh_11000 | …-Ht0003-HipZone0-HullWheel-Unitree-Go2W | 同上 | mjlab_go2w_hipzone0_mesh_11000 (94033a80)，融合包 fused_hipzone0_mesh_11000_climb8500 |
| climb_v6b_8500 | Climb-Blind-DC-H65-FlatPose-Bar2-Unitree-Go2W | warmstart/climb_v6_4500 | mjlab_go2w_climb_v6b_8500 (e324d680)，融合包的爬台策略（按住 RB） |
| flat_toer_straight_10998 | G | warmstart/flat_en5e4_7999 | mjlab_go2w_flat_toer_hipzone0_straight_10998 (4d8ee1b4) |
| trig_t1b_12497 | G-Long-Cyl-Trig | warmstart/vxstep_s1a_9498 | mjlab_go2w_flat_toer_trig_alt_12497 (48f4ded9)，髋角触发交替迈步的第一版 |
| trig_sp31_18696 | G-Long-Cyl-Trig-Thigh | warmstart/trig_z5_17697 | mjlab_go2w_flat_toer_trig_sp31_18696 (65c5d45d)，目前最好的迈步策略；用户反馈偏软、迈得太勤 |
| pit_v13_21599 | Pit-V13-Unitree-Go2W | warmstart/pit_v12_19600 | 凹台正着爬，推荐（11-27） |
| pit_v19_24900 | Pit-V19-Unitree-Go2W | warmstart/pit_v18_24150 | 凹台斜着爬 ±30°，推荐（11-27） |
| bar_v1_27650 | Bar-V1-Unitree-Go2W | warmstart/pit_v22_26550 | 条带 + 45°，仿真成功率 84%（11-27） |

## warmstart/

| 目录 | 是谁的起点 | 说明 |
|---|---|---|
| flat_en5e4_7999 | rough_en5e4、四个 hipzone、flat_toer_straight | Flat-…-Cmd-Dgv2-M22-LowNoise + leg_energy −5e-4，4096 env 从零训练；本身也有 train.sh。部署名 mjlab_go2w_dgv2_m22_lownoise_ht0003_en5e4_n4096_7999 (eaf38a43) |
| dgv2_m22_w05_a8ea1db_7999 | rough_straight_h6 | 原始 run 没找到，已转成 rough 输入维度，无 params |
| fb_low_m22_init_5997 | fb_low_m22 | 原始 run 没记录，无 params |
| climb_v6_4500 | climb_v6b | 任务已删，无 train.sh |
| pit_v12_19600 / pit_v18_24150 / pit_v22_26550 | pit_v13 / pit_v19 / bar_v1 | 中间版本的 Pit 任务已删，无 train.sh |
| vxstep_s1a_9498 | trig_t1b | VxStep 任务已删，无 train.sh |
| trig_k1_12950 | trig_q3 | K1，T1b + 大腿约束，12-02 上过实机（hipzone 分支 92d834b），部署名 …trig_k1_12950 (3d25f765) |
| trig_q3_14699 | trig_w4 | Q3，慢抬腿（落地一次性奖励） |
| trig_w4_16198 | trig_z5 | W4，action_rate −0.2 压抬脚爆发 |
| trig_z5_17697 | trig_sp31 | Z5 |

迈步链：S1A → T1b → K1 → Q3 → W4 → Z5 → SP31，除了 S1A 每一步都有 train.sh。为什么这样走，见 [notes.md](notes.md)。
