# 中文报告的图表与排版

这里使用 [CVPR 2026 终稿模板](https://github.com/cvpr-org/author-kit/tree/CVPR2026-v1%28latex%29)，原样保留 `cvpr.sty` 和 `ieeenat_fullname.bst`。中文字体、摘要和图表名称在 `setup.tex` 中配置。完整的实验方法和数据来源见 [MLreport](https://github.com/Moraxusio/MLreport)。

## 只需要复查数字或图表

在本目录运行 `python3 assets.py`，即可从 14 张汇总表和全量重训计时生成 5 幅图及 8 张表的 TeX 文件。无需训练模型。表 8 中，斜线左侧来自 `summary/timing.csv`，右侧来自 `checks/full_rerun.csv`。脚本优先读取本目录里的数据，找不到时从上一级目录读取。

从仓库运行时请先进入 `report` 目录。使用单独交付的中文 LaTeX 源码包时，请直接进入解压目录。

## 编译 PDF

使用 Linux、Python 3.11、Tectonic 0.15.0 和 fontconfig。Debian 系统需要 `fontconfig fonts-urw-base35 fonts-noto-cjk`。确保 `tectonic` 在 PATH 中，或用 `TECTONIC` 指定绝对路径。首次运行需要联网获取 TeX 宏包，已有完整缓存时可以设置 `OFFLINE=1`。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install fonttools==4.69.1
PYTHON=.venv/bin/python bash run.sh
```

- 公开仓库默认编译 `gallery.tex`，生成 3 页的图表复核文件 `gallery.pdf`。图表编号与报告一致。
- 中文源码包另含 `report_zh.tex`。存在该文件时默认生成 6 页的 `report_zh.pdf`。使用 `bash run.sh gallery` 可单独编译图表复核文件。
- `assets.py` 每次都会重建图表。修改图例或精度请编辑这个脚本。声明、图注和正文可在各自的主 TeX 文件中编辑。参考文献保存在 `references.bib`。
- 在本地署名时，可在同目录新建 `identity.tex`，将下例中的姓名与学号换成自己的信息。该文件由 Git 忽略，打包脚本也不会收录它。更新署名后需重新检查分页。

```tex
\author{姓名\quad 学号\quad 机器学习课程报告\\
  {\ttfamily\small\url{https://github.com/Moraxusio/MLreport}}}
```

## 可选的 PDF 核验

核验需要 PyMuPDF、Poppler 的 `pdffonts` 和 Ghostscript 的 `gs`。从 Git 克隆的仓库会将当前提交号写入 `version.tex`，单独交付的源码包已经包含该文件。若使用 GitHub 下载的无版本记录的 ZIP，编译时可用环境变量 `MLREPORT_REVISION` 指定该版本完整的 40 位提交号。

```bash
.venv/bin/python -m pip install pymupdf
.venv/bin/python check_pdf.py gallery.pdf
```

核验包括模板文件、链接、页面尺寸、印刷边界、字体嵌入、图表编号、效用差标注和八张表的逐行内容。脚本在临时目录中从汇总表重新生成对照表。检查中文提交版时将参数改成 `report_zh.pdf`。

本地有中文正文并完成编译后，可执行 `.venv/bin/python package.py ../delivery`。输出目录下的 `BB` 文件夹仅含中文 PDF，源码包保存在外层。脚本不访问 BB 平台。
