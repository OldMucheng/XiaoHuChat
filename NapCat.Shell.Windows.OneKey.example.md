# NapCat

NapCat/QQ 运行环境默认放在本地私有目录中，不随仓库提交。

为避免泄露登录状态、WebUI token、QQ 号和本机生成文件，仓库默认通过 `.gitignore` 忽略 `XiaoHu_local_env/` 和根目录下的 `NapCat.Shell.Windows.OneKey/`。

需要 QQ 接入时，请自行安装 NapCat，并确保这里存在：

```text
XiaoHu_local_env/NapCat.Shell.Windows.OneKey/NapCat.Shell/launcher.bat
```

如果你想把 NapCat 放在其他位置，可以在本地 `.env` 中设置 `NAPCAT_DIR`。

`loadNapCat.js` 会由 NapCat 启动脚本按当前目录动态生成，不应提交到仓库。
