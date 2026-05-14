generation_config.json 推荐配置示例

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
