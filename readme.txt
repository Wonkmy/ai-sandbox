generation_config.json 推荐配置示例

新的结构说明

- generation_config.json 是推理配置入口。
- train_config.json 是训练配置入口。
- model.family 用来选择模型家族，可选值：sd15、sdxl、sd35、flux。
- runtime.offline 用来控制是否强制只走本地缓存和本地文件。
- generators/ 下面收纳了所有推理代码：配置解析、运行时设置、路由、共享工具、各模型家族生成器。
- trainers/ 下面收纳了所有训练代码：训练配置解析、训练路由、共享命令拼装、各模型家族训练器。
- test.py 现在是根目录唯一的交互入口：输入 1 走训练，输入 2 走推理。
- 推理实际入口在 generators/app.py。
- 训练实际入口在 trainers/app.py。

训练模式说明

- 当前项目内置了 SD1.5 和 SDXL 的训练命令包装。
- train_config.json 里最关键的是这几个字段：
	model.family
	model.base_model
	model.kohya_root
	data.train_data_dir
	output.output_dir
- 训练本体仍然依赖 kohya_ss，当前代码会去调用 kohya_ss 里的 sd-scripts。
- 如果你选择 sd35 或 flux 训练，当前代码会直接给出未接入提示，不会假装开始训练。
- 首次使用前，请先把 train_config.json 里的路径改成你自己的真实路径。

离线模式说明

- runtime.offline = false：允许在缺少配置或缓存时联网补齐。
- runtime.offline = true：强制只读本地文件和本地缓存，不允许联网。
- 如果离线模式下缺少必要缓存，控制台会提示你先把 runtime.offline 改回 false，联网补齐一次后再切回 true。

最小推荐模型配置

{
	"model": {
		"family": "sd15",
		"base_model": "E:/models/your-model.safetensors",
		"lora_model": "E:/models/your-lora.safetensors",
		"controlnet_model": null,
		"device": "cuda",
		"dtype": "float16"
	}
}

模型家族选择建议

- sd15：最稳，最省显存，最适合本地快速出图。
- sdxl：画质更好，显存需求更高。
- sd35：适合 SD3.5 单文件本地模型；当前项目支持 txt2img、img2img、inpaint，以及 txt2img ControlNet。
- flux：适合 FLUX 单文件本地模型；支持 txt2img、img2img、inpaint、ControlNet。

conditioning 下面这 4 个字段，本质上都是图片路径：

- uv_mesh
	填写 UV 布局图的路径。当前实现里会把它当作 ControlNet 的条件图使用。
	这里期望的是图片路径，不是 .obj、.fbx 这类原始 3D 网格文件。

- control_image
	填写 ControlNet 条件图路径，比如 canny 边缘图、深度图、法线图、姿态图、线稿图等。
	不要和 uv_mesh 同时填写。

- mask_image
	填写局部重绘使用的蒙版图路径。
	通常白色表示需要重绘，黑色表示保留原图区域。

- reference_image
	填写参考图路径。
	如果只填写这个字段，脚本会走 img2img。
	如果 reference_image 和 mask_image 同时填写，脚本会走 inpaint。

推荐配置示例

1. 纯文生图

{
	"conditioning": {
		"uv_mesh": null,
		"control_image": null,
		"mask_image": null,
		"reference_image": null
	}
}

2. 使用参考图的 img2img

{
	"conditioning": {
		"uv_mesh": null,
		"control_image": null,
		"mask_image": null,
		"reference_image": "./inputs/reference.png"
	}
}

3. 使用参考图和蒙版的 inpaint

{
	"conditioning": {
		"uv_mesh": null,
		"control_image": null,
		"mask_image": "./inputs/mask.png",
		"reference_image": "./inputs/reference.png"
	}
}

4. ControlNet 文生图

{
	"model": {
		"base_model": "E:/dev/AIgent/kohya_ss/models/v1-5-pruned-emaonly.safetensors",
		"lora_model": "E:/dev/AIgent/kohya_ss/outputs/newskill.safetensors",
		"controlnet_model": "E:/models/controlnet/canny",
		"device": "cuda",
		"dtype": "float16"
	},
	"conditioning": {
		"uv_mesh": null,
		"control_image": "./inputs/canny.png",
		"mask_image": null,
		"reference_image": null
	}
}

5. 使用 UV 图作为 ControlNet 条件图

{
	"model": {
		"base_model": "E:/dev/AIgent/kohya_ss/models/v1-5-pruned-emaonly.safetensors",
		"lora_model": "E:/dev/AIgent/kohya_ss/outputs/newskill.safetensors",
		"controlnet_model": "E:/models/controlnet/tile-or-custom",
		"device": "cuda",
		"dtype": "float16"
	},
	"conditioning": {
		"uv_mesh": "./inputs/uv_layout.png",
		"control_image": null,
		"mask_image": null,
		"reference_image": null
	}
}

6. ControlNet 加参考图

{
	"conditioning": {
		"uv_mesh": null,
		"control_image": "./inputs/depth.png",
		"mask_image": null,
		"reference_image": "./inputs/reference.png"
	}
}

7. ControlNet 加局部重绘

{
	"conditioning": {
		"uv_mesh": null,
		"control_image": "./inputs/pose.png",
		"mask_image": "./inputs/mask.png",
		"reference_image": "./inputs/reference.png"
	}
}

快速判断规则

- 全部留空：纯文生图。
- 只填写 reference_image：img2img。
- reference_image 加 mask_image：inpaint。
- 填写 control_image 或 uv_mesh：ControlNet 条件生图。
- control_image 或 uv_mesh 加 reference_image：ControlNet img2img。
- control_image 或 uv_mesh 加 reference_image 加 mask_image：ControlNet inpaint。

当前代码里的校验规则

- uv_mesh 和 control_image 不能同时填写。
- mask_image 不能单独使用，必须和 reference_image 一起填写。
- 如果填写了 control_image 或 uv_mesh，就必须同时填写 model.controlnet_model。
- generation.width 和 generation.height 必须是 8 的倍数。
- generation.image_strength 必须在 0 到 1 之间。
