train_config.json 中文注释版

用途

- 这是训练模式的配置文件说明，对应当前项目里的 train_config.json。
- 运行 test.py 后输入 1，会读取这份配置并调用 kohya_ss 的训练脚本。
- 当前项目已接入 SD1.5 和 SDXL 训练。
- 如果 model.family = sdxl，会调用 kohya_ss/sd-scripts/sdxl_train_network.py。
- 如果 model.family = sd15，会调用 kohya_ss/sd-scripts/train_network.py。

8GB 显卡下的 SDXL 推荐思路

- 第一轮先用 resolution = 512，先确认能稳定跑通。
- 跑通以后再尝试 resolution = 640。
- train_batch_size 建议先固定为 1。
- gradient_accumulation_steps 建议先保持 1。
- network_dim 建议 8 或 16；当前模板用 16，更稳妥。
- text_encoder_lr 建议明显低于 unet_lr；当前模板是 1e-5 对 1e-4。
- 开启 cache_latents 和 gradient_checkpointing，优先换稳定和省显存。
- 如果环境支持，再考虑开 sdpa 或 xformers，但两者不要同时开。

字段说明

{
  "model": {
    "family": "sdxl",
    // 训练家族。
    // 当前项目支持：sd15、sdxl。
    // sd35 和 flux 目前在训练路径里还没有接入。

    "base_model": "E:/dev/AIgent/kohya_ss/models/gameIconInstitute_v4XL.safetensors",
    // 底模路径。
    // 训练出来的是基于这个底模的 LoRA，而不是完整新大模型。
    // 这里必须是和 family 对得上的模型，比如 sdxl 就要配 SDXL 底模。

    "kohya_root": "E:/dev/AIgent/kohya_ss",
    // kohya_ss 根目录。
    // 代码会去这里找 sd-scripts 和它自己的 Python 环境。

    "python_executable": null
    // 可选。
    // 如果你想强制指定某个 Python 解释器来跑 kohya，就填完整路径。
    // null 表示自动寻找：先找 kohya_root/.venv，再找 kohya_root/venv，最后才退回当前项目 Python。
  },

  "data": {
    "train_data_dir": "E:/train/sdxl_train",
    // 训练数据目录。
    // 这里不是单张图片路径，而是训练集根目录。
    // 目录组织仍然要符合 kohya_ss 的训练习惯。

    "reg_data_dir": null,
    // 正则图目录，可选。
    // 不需要就填 null。
    // 如果你做人物或风格 LoRA，后面觉得泛化不稳，可以再补正则图。

    "caption_extension": ".txt",
    // 标注文件后缀。
    // 最常见就是 .txt，表示每张图旁边配一个同名 txt 标注。

    "shuffle_caption": false,
    // 是否打乱 tag/caption 顺序。
    // 如果你的标注是标签型、逗号分隔式，常见做法是 true。
    // 如果你的标注是更完整的自然语言句子，通常不建议乱打。

    "keep_tokens": 0
    // 打乱 caption 时，前面保留多少个 token 不参与打乱。
    // 常用于把角色名、触发词固定在前面。
    // 0 表示不做特殊保留。
  },

  "output": {
    "output_dir": "E:/train/sdxl_output",
    // 训练产物输出目录。
    // 保存出来的 LoRA 权重会放这里。

    "logging_dir": "E:/train/sdxl_logs",
    // 日志目录。
    // 训练日志、曲线等通常会落到这里。

    "output_name": "my_sdxl_lora",
    // 输出文件前缀。
    // 最终文件名一般会基于它再追加 epoch 或 step 编号。

    "save_model_as": "safetensors",
    // 保存格式。
    // 推荐保持 safetensors。

    "save_every_n_epochs": 1,
    // 每多少个 epoch 保存一次。
    // 1 表示每轮都存，方便回看中间结果，但更占空间。

    "save_every_n_steps": null
    // 可选。
    // 如果你更想按 step 保存，就填一个整数，比如 200。
    // null 表示不启用按 step 保存。
  },

  "training": {
    "resolution": 512,
    // 训练分辨率。
    // 对 8GB 显卡上的 SDXL，建议先从 512 起步，稳定后再试 640。

    "enable_bucket": true,
    // 是否开启 bucket。
    // 数据尺寸不统一时，通常建议打开。

    "min_bucket_reso": 256,
    // bucket 最小分辨率。

    "max_bucket_reso": 1024,
    // bucket 最大分辨率。

    "bucket_reso_steps": 64,
    // bucket 步长。
    // 常见值是 64。

    "network_module": "networks.lora",
    // 网络类型。
    // 当前模板训练的是标准 LoRA。

    "network_dim": 16,
    // LoRA rank。
    // 更小更省，更大更强但也更容易过拟合。

    "network_alpha": 16,
    // LoRA alpha。
    // 常见做法是和 network_dim 保持一致。

    "optimizer_type": "AdamW8bit",
    // 优化器。
    // 本地小显存常用，比较省显存。

    "learning_rate": 0.0001,
    // 总学习率。
    // 你同时设置了 unet_lr 和 text_encoder_lr 时，更主要看那两个分项值。

    "unet_lr": 0.0001,
    // UNet 学习率。
    // LoRA 的主训练部分通常主要看这里。

    "text_encoder_lr": 0.00001,
    // 文本编码器学习率。
    // 一般会比 unet_lr 小一些，更保守。

    "lr_scheduler": "cosine",
    // 学习率调度器。

    "lr_warmup_steps": 100,
    // 学习率预热步数。

    "train_batch_size": 1,
    // batch size。
    // 8GB 显卡上训练 SDXL，建议先固定 1。

    "gradient_accumulation_steps": 1,
    // 梯度累计步数。
    // 想变相增大总 batch 时可以调高，但训练节奏会变。

    "max_train_epochs": 10,
    // 最大 epoch 数。
    // 整个数据集会重复训练多少轮。

    "max_train_steps": null,
    // 可选。
    // 如果你想直接按总步数截停训练，可以填整数。
    // null 表示主要按 max_train_epochs 控制。

    "mixed_precision": "fp16",
    // 混合精度训练模式。
    // 小显存常用 fp16。

    "save_precision": "fp16",
    // 保存权重时使用的精度。

    "cache_latents": true,
    // 是否缓存 latent。
    // 一般能加快训练，但会增加一些缓存占用。

    "gradient_checkpointing": true,
    // 是否开启梯度检查点。
    // 能省显存，但速度会慢一点。

    "sdpa": false,
    // 是否启用 PyTorch SDPA 注意力。
    // 如果环境兼容，这通常比默认更省一些资源。
    // 不要和 xformers 同时设为 true。

    "xformers": false,
    // 是否启用 xformers 注意力。
    // 也常用于省显存。
    // 不要和 sdpa 同时设为 true。

    "clip_skip": null,
    // 仅对 SD1.5 训练路径有意义。
    // SDXL 训练一般不需要它。

    "noise_offset": null,
    // 可选噪声偏移。
    // 有些训练流派会用它来调整高光或画面对比表现。
    // 不确定时先留 null。

    "cache_text_encoder_outputs": true,
    // 主要对 SDXL 训练路径生效。
    // 当前项目里如果 family=sdxl 且它为 true，会追加 --cache_text_encoder_outputs。

    "seed": 778854
    // 随机种子。
    // 主要用于让训练更可复现。
  }
}

按你当前这份模板，最常改的字段

- model.base_model
- data.train_data_dir
- output.output_name
- training.resolution
- training.network_dim
- training.max_train_epochs
- training.unet_lr
- training.text_encoder_lr

最小实用改法

- 只换底模：改 model.base_model。
- 只换训练集：改 data.train_data_dir。
- 开新实验：改 output.output_name，避免覆盖旧结果。
- 显存吃紧：先保持 resolution=512、batch=1、打开 cache_latents 和 gradient_checkpointing。
- 训练太弱：先尝试把 max_train_epochs 稍微加大，再考虑把 network_dim 从 16 提到 32。
- 容易过拟合：优先降 epoch、降 learning rate，或者补 reg_data_dir。