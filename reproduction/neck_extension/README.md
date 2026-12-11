# 延长颈部实验代码归档（2026-12-11）

保存服务器实际执行的脚本。主项目的 `src/`、`scripts/` 包含较新的可选功能，`shared_frozen/` 保留这些实验使用的冻结代码，避免后续修改影响复现。`snapshot_manifest.json` 记录归档源文件的 SHA256。服务器主目录较旧的两个实现单独放在 `server_main_variants/`，没有覆盖本地主项目的小CNN或修正器支持。

## 实验范围

|目录|用途|
|---|---|
|NeckExtension36|19/20头的颈端延长70层、8倍细网格生成、完整视野SMO及裁剪、服务器FBP|
|NeckPnP37|延长后SMO初值的10轮递减sigma PnP|
|NeckBPnP38|同一数据先经冻结B组第40轮UNet，接相同PnP，保存初值和最终重建|
|NeckUNet39|延长训练模体、重新生成训练/验证数据、从头训练残差UNet、19/20头直接恢复及FBP|

NeckUNet39 在本次提交时处于**造数据阶段**，训练和19/20评估尚未完成。代码上传不表示新训练已得到最终结果。

## 数据与训练约定

01–16头每头500视角，共8000训练样本；17–18头1000验证样本。19/20头各720视角仅测试，不进入训练或选模。颈端截面沿负z外挤70层，原体素逐位保留，ImageCenterZ补偿-35层厚，原有解剖物理坐标不变。恒截面延拓属于边界诊断，不能解释为真实新增解剖。

完整探测器600高×500宽，8倍网格4800×4000。先正投影、复场传播、强度积分下采样、焦斑/噪声和SMO，再中央裁剪到256×496（Python行172:428、列2:498）。SMO与GT clip到[0,0.16]后除0.16。各头保留原NF、几何、剂量、角度采样；测试切片无需平移对应。

新UNet结构沿用B组：单通道残差UNet、model_chl=32、直接残差、输出无激活。L1监督、AdamW lr=1e-4、weight_decay=1e-4、batch8、CosineAnnealingLR，40epoch，从头训练，不加载旧B。验证L1选best，另每5轮保存完整checkpoint。没有物理项、PnP或额外去噪。

PnP37/38的sigma在归一化吸收域从0.001几何递减至0.0005，共10轮。每轮最多20步带二次锚定的数据项更新，再冻结去噪器去噪。alpha1=100000，随sigma平方反比增长。真实传播观测作目标，非F(GT)。B与去噪器不重训。

## 运行与外部依赖

这是**原服务器路径的执行快照**，不是开箱即用的数据包。脚本仍引用 `/home/zhujingping/AICT-code` 和 `/home/zhujingping/env`。迁移机器必须调整路径、GPU编号和外部库位置。不要直接在已有实验目录覆盖运行。

可在原服务器新建目录时使用：

```bash
python reproduction/neck_extension/stage.py --project /home/zhujingping/AICT-code --runs NeckUNet39
```

该命令拒绝覆盖已有的同名实验。NeckUNet39的顺序为：`inspect_endpoints.py`、`prepare_neck.py`、MATLAB两视角生成、`check_smoke.py`、`train_neck.py --config .../smoke_train.yaml`。实际运行还需确认冒烟权重有限、检查通过后写入SMOKE_PASS，才执行 `pipeline.py`。不要仅创建空标记来绕过检查。

MATLAB生成依赖 Parallel Computing Toolbox、`matlab_functions`、`mango_matlab-master`、单能50keV能谱及焦斑MTF；Taichi正投影/FBP需要原Reconstruction_program_taichi工具和原材料模体。Python依赖见主项目requirements，生成/重建另需匹配原环境的Taichi版本。归档包含私有路径适配的GPU传播/FPJ接口和FBP后端代码，但不包含MATLAB安装或整个外部库。

19/20测试复用NeckExtension36的`merged`数据；主项目的普通数据清单需按本机路径重建。归档不含原始模体、投影RAW、训练缓存、权重、日志大文件、凭据或SSH配置。运行后所有大产物继续保存在被Git忽略的 `runs/` 下。

服务器清理已删除AxialShift35及旧cache，不能再把这些已清理路径当作运行输入。NeckExtension36的`merged`、`phantoms`和当前NeckUNet39保留。
