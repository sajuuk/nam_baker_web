/**
 * NAM Baker 发布页配置文件
 * 后续发布 Windows / macOS 安装包、Web 端地址或第四步配图时，只需修改此文件即可。
 */
window.NAM_BAKER_CONFIG = {
  // 第四步配图接口：填入图片路径（例如 "media/devices.png"）或外链 URL；留空则显示预留接口视图
  step4Image: "",
  step4ImageAlt: "将 NAM 文件导入到任意设备中进行使用",

  // 下载与在线体验入口（填入有效 URL 后按钮自动激活为可点击下载/跳转）
  downloads: {
    windows: "https://github.com/sajuuk/nam_baker_web/releases/download/v0.1.0/nam-baker-v0.1.0-win64-cuda.zip",
    mac:     "", // 待 macOS 编译完成后填入
    web:     "./web/",
  },

  // 版本标签
  version: "v0.1.0",
};
