# -*- coding: utf-8 -*-
"""
基于原模板 (创新点三 (2).pptx) 重建 PPT
保留封面 + 母版样式，替换内容为 HTML 叙事结构
"""
from pptx import Presentation
from pptx.util import Emu, Pt, Cm
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from lxml import etree
import copy

LQ = '\u201c'; RQ = '\u201d'
FN = '\u5fae\u8f6f\u96c5\u9ed1'

# 原模板尺寸 (EMU)
SW = 8640763   # slide width
SH = 4860925   # slide height

# 颜色
HDR_BG  = RGBColor(0x13, 0x35, 0x8B)   # header bar #13358B
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
BLACK   = RGBColor(0x00, 0x00, 0x00)
GRAY_M  = RGBColor(0x80, 0x80, 0x80)
GRAY_L  = RGBColor(0xC0, 0xC0, 0xC0)
GRAY_BG = RGBColor(0xF0, 0xF0, 0xF5)
BLUE_LT = RGBColor(0x81, 0xCF, 0xEB)

# Header 尺寸 (EMU, from analysis)
HDR_H = 603504      # header height
HDR_TITLE_L = 502920  # title left offset
HDR_TITLE_T = 48194   # title top (inside header)
HDR_TITLE_W = 7921917 # title width

# 内容区域
CONTENT_T = 750000   # content top (below header)
CONTENT_B = 4400000  # content bottom
CONTENT_L = 350000   # left margin
CONTENT_R = SW - 350000
CONTENT_W = CONTENT_R - CONTENT_L

def emu(inches):
    return int(inches * 914400)

def cm(val):
    return int(val * 360000)

# ═══════════ 打开原模板 ═══════════
prs = Presentation(r'E:\Desktop\开题内容\创新点三 (2).pptx')

# 删除 slides 2-8 (保留 slide 1 封面)
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
for sid in ids[1:]:  # skip first (cover)
    rId = sid.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
    if rId:
        prs.part.drop_rel(rId)
    sldIdLst.remove(sid)
print(f"After delete: {len(prs.slides)} slide(s)")

BLANK = prs.slide_layouts[6]  # 空白 layout


# ═══════════ 工具函数 ═══════════
def add_header(sld, title_text):
    """添加深蓝色 header bar + 白色标题"""
    bar = sld.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, HDR_H)
    bar.fill.solid(); bar.fill.fore_color.rgb = HDR_BG
    bar.line.fill.background()
    tb = sld.shapes.add_textbox(HDR_TITLE_L, HDR_TITLE_T, HDR_TITLE_W, HDR_H - 60000)
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text; p.font.size = Pt(18); p.font.bold = True
    p.font.color.rgb = WHITE; p.font.name = FN; p.alignment = PP_ALIGN.LEFT

def add_txt(sld, l, t, w, h, text, fs=11, bold=False, clr=BLACK, al=PP_ALIGN.LEFT):
    tb = sld.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text; p.font.size = Pt(fs); p.font.bold = bold
    p.font.color.rgb = clr; p.font.name = FN; p.alignment = al
    return tb

def add_ml(sld, l, t, w, h, lines, fsizes=None, bolds=None, al=None):
    tb = sld.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(fsizes[i] if fsizes else 10)
        p.font.bold = bolds[i] if bolds else False
        p.font.color.rgb = BLACK; p.font.name = FN
        p.alignment = al if al else PP_ALIGN.LEFT
    return tb

def add_box(sld, l, t, w, h, fill=None, bdr=BLACK, bw=Pt(1),
            text='', fs=11, bold=False, clr=BLACK, al=PP_ALIGN.CENTER):
    s = sld.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    s.fill.solid(); s.fill.fore_color.rgb = fill if fill else WHITE
    s.line.color.rgb = bdr; s.line.width = bw
    tf = s.text_frame; tf.word_wrap = True; tf.auto_size = None
    p = tf.paragraphs[0]
    p.text = text; p.font.size = Pt(fs); p.font.bold = bold
    p.font.color.rgb = clr; p.font.name = FN; p.alignment = al
    return s

def add_fbox(sld, l, t, w, h, texts, fsizes=None, bolds=None):
    s = sld.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    s.fill.solid(); s.fill.fore_color.rgb = BLACK
    s.line.color.rgb = BLACK; s.line.width = Pt(1)
    tf = s.text_frame; tf.word_wrap = True; tf.auto_size = None
    for i, txt in enumerate(texts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = txt
        p.font.size = Pt(fsizes[i] if fsizes else 11)
        p.font.bold = bolds[i] if bolds else True
        p.font.color.rgb = WHITE; p.font.name = FN; p.alignment = PP_ALIGN.CENTER
    return s

def add_rect(sld, l, t, w, h, fill=None, bdr=BLACK, bw=Pt(1)):
    s = sld.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    s.fill.solid(); s.fill.fore_color.rgb = fill if fill else WHITE
    s.line.color.rgb = bdr; s.line.width = bw
    return s

def add_arr(sld, x, y, w):
    c = sld.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, emu(0.18))
    c.fill.solid(); c.fill.fore_color.rgb = BLACK
    c.line.color.rgb = BLACK; c.line.width = Pt(0.5)

def add_callout(sld, l, t, w, h, label, text):
    add_rect(sld, l, t, w, h, bdr=BLACK, bw=Pt(1.5))
    add_txt(sld, l+emu(0.1), t+emu(0.04), emu(1.5), emu(0.2),
            label, fs=8, bold=True, clr=HDR_BG)
    add_rect(sld, l+emu(0.1), t+emu(0.22), emu(0.9), Pt(1), fill=HDR_BG, bdr=HDR_BG, bw=Pt(0))
    add_txt(sld, l+emu(0.1), t+emu(0.28), w-emu(0.2), h-emu(0.32),
            text, fs=10)

def add_caption(sld, text, t=None):
    add_txt(sld, emu(0.5), t or emu(4.7), emu(8.45), emu(0.3),
            text, fs=9, clr=GRAY_M, al=PP_ALIGN.CENTER)


# ═══════════ Slide 1: 传统通信 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 1 \u00b7 从传统通信讲起  |  传统通信为什么不怕信道漂移')

# 分层标注
add_txt(sld, emu(0.5), emu(0.85), emu(2.5), emu(0.2),
        '\u2014 第 1 层：与信道无关 \u2014', fs=8, clr=GRAY_M, al=PP_ALIGN.CENTER)
add_txt(sld, emu(4.5), emu(0.85), emu(4.5), emu(0.2),
        '\u2014 第 2 层：显式追踪信道 \u2014', fs=8, clr=GRAY_M, al=PP_ALIGN.CENTER)

yb = emu(1.3); bh = emu(0.85); bw1 = emu(1.3)
add_box(sld, emu(0.25), yb+emu(0.1), emu(0.9), emu(0.65), text='图像 x\nSource', fs=10, bold=True)
add_box(sld, emu(1.35), yb, bw1, bh, text='信源编码\nJPEG/H.265\n只管压缩', fs=9)
add_box(sld, emu(2.85), yb, bw1, bh, text='信道编码\nLDPC/Turbo\n+ Pilot', fs=9)
add_fbox(sld, emu(4.35), yb+emu(0.1), emu(1.15), emu(0.65),
         ['信道 h','会漂移','可估计'], fsizes=[11,8,8], bolds=[True,False,False])
add_box(sld, emu(5.7), yb, emu(1.6), bh, text='均衡器 E_\u0125\npilot估计\u0125\n补偿 z\u2192\u017a', fs=9)
add_box(sld, emu(7.5), yb, emu(1.2), bh, text='信源解码\nJPEG解码\n与信道无关', fs=9)
add_box(sld, emu(8.85), yb+emu(0.1), emu(0.45), emu(0.65), text='x\u0302', fs=13, bold=True)
for x in [1.15, 2.65, 4.15, 5.5, 7.3, 8.7]:
    add_arr(sld, emu(x), yb+emu(0.33), emu(0.18))

add_txt(sld, emu(2.5), emu(2.45), emu(4.5), emu(0.25),
        'Pilot 反馈回路：均衡器实时追踪信道 \u0125', fs=9, clr=GRAY_M, al=PP_ALIGN.CENTER)

add_caption(sld, '传统通信是两层解耦：信源编码只管压缩，信道编码+pilot+均衡器实时追踪信道 h 的变化。',
            t=emu(2.8))

add_callout(sld, emu(0.3), emu(3.2), emu(8.85), emu(0.9),
            '关键结论',
            f'传统通信有一个{LQ}信道追踪回路{RQ}\u2014\u2014pilot 每帧都在测量信道，'
            f'均衡器每帧都在补偿。信道变化被显式地、逐帧地吸收。')

# ═══════════ Slide 2: JSCC 丢了追踪回路 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 2 \u00b7 转到 JSCC  |  JSCC 融合了两层，但也丢了追踪回路')

yb = emu(1.2)
add_box(sld, emu(0.25), yb+emu(0.1), emu(0.9), emu(0.7), text='图像 x\nSource', fs=10, bold=True)
add_box(sld, emu(1.4), yb, emu(2.5), emu(1.0),
        text='JSCC Encoder E_\u03b8e\n压缩 + 信道保护\n两层融合为一个网络\n\u03b8e 静态、pilot-free', fs=9)
add_fbox(sld, emu(4.2), yb+emu(0.15), emu(1.5), emu(0.65),
         ['信道 h \u00b7 会漂移','水下光：散射\u00b7湍流\u00b7吸收'], fsizes=[11,8], bolds=[True,False])
add_box(sld, emu(6.0), yb, emu(2.3), emu(1.0),
        text='JSCC Decoder D_\u03b8d\n信道补偿 + 图像重建\n两层融合为一个网络\n\u03b8d 静态、pilot-free', fs=9)
add_box(sld, emu(8.55), yb+emu(0.1), emu(0.7), emu(0.7), text='x\u0302 ?', fs=13, bold=True)
for x in [1.15, 3.9, 5.7, 8.3]:
    add_arr(sld, emu(x), yb+emu(0.38), emu(0.22))

add_txt(sld, emu(2.0), emu(2.5), emu(5.5), emu(0.3),
        '\u2717 没有 Pilot \u00b7 没有均衡器 \u00b7 没有信道追踪回路',
        fs=12, bold=True, al=PP_ALIGN.CENTER)

add_caption(sld, 'JSCC 用一个端到端网络同时干信源编码和信道编码的活\u2014\u2014'
        '但也把 pilot + 均衡器那套追踪机制彻底去掉了。', t=emu(2.9))

add_callout(sld, emu(0.3), emu(3.35), emu(8.85), emu(0.85),
            'JSCC 的结构性盲区',
            f'信道适配能力被隐式固化在网络参数 \u03b8 中。参数一旦训完就是死的，'
            f'h 一变模型直接失配\u2014\u2014没有 pilot 感知它、没有均衡器补偿它。')

# ═══════════ Slide 3: latent 分布偏离 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 3 \u00b7 失配可视化  |  信道漂移 = latent 分布偏离训练区')

# 左：latent 空间图
# 坐标轴
add_rect(sld, emu(0.4), emu(3.6), emu(3.8), Pt(1.5), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_rect(sld, emu(0.4), emu(0.85), Pt(1.5), emu(2.75), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_txt(sld, emu(3.8), emu(3.65), emu(1.2), emu(0.2), 'latent dim 1', fs=8, clr=GRAY_M)
add_txt(sld, emu(0.15), emu(0.7), emu(0.5), emu(0.2), 'dim 2', fs=8, clr=GRAY_M)

# 训练区椭圆
ell = sld.shapes.add_shape(MSO_SHAPE.OVAL, emu(0.8), emu(1.3), emu(2.0), emu(1.3))
ell.fill.background(); ell.line.color.rgb = GRAY_M; ell.line.width = Pt(1); ell.line.dash_style = 3
add_txt(sld, emu(0.8), emu(1.0), emu(2.0), emu(0.25),
        '训练信道 p_train(z\')', fs=9, bold=True, al=PP_ALIGN.CENTER)
for cx, cy in [(1.3,1.9),(1.6,1.7),(1.9,2.1),(1.4,2.3),(1.7,1.9),(2.0,1.8)]:
    d = sld.shapes.add_shape(MSO_SHAPE.OVAL, emu(cx), emu(cy), emu(0.08), emu(0.08))
    d.fill.solid(); d.fill.fore_color.rgb = BLACK; d.line.fill.background()

# 测试区椭圆
ell2 = sld.shapes.add_shape(MSO_SHAPE.OVAL, emu(2.6), emu(2.5), emu(1.5), emu(0.9))
ell2.fill.background(); ell2.line.color.rgb = BLACK; ell2.line.width = Pt(2)
add_txt(sld, emu(2.5), emu(3.4), emu(1.8), emu(0.2),
        '测试信道 p_test(z\')', fs=9, bold=True, al=PP_ALIGN.CENTER)

add_arr(sld, emu(2.1), emu(2.2), emu(0.5))
add_txt(sld, emu(2.0), emu(2.0), emu(0.8), emu(0.2), '信道漂移', fs=9, bold=True)

# 右侧文字
rx = emu(4.8)
add_ml(sld, rx, emu(0.85), emu(4.5), emu(3.5),
    ['故事翻译', '',
     '训练时 z\' 集中在虚线椭圆内，D_\u03b8d 只在这片区域学得好。', '',
     '测试时信道漂移 \u2192 z\' = z + n_h 分布变了',
     '\u2192 latent 云被推到训练时没见过的位置。', '',
     'DOMAIN GAP:',
     '\u0394 = E_test[L_task] - E_train[L_task] > 0', '',
     f'静态 \u03b8d 只对训练区有效。信道一漂，',
     f'latent 出圈，模型就抓瞎\u2014\u2014追不回来。'],
    fsizes=[8,4,10,4,10,10,4,8,10,4,10,10],
    bolds=[True,False,False,False,False,False,False,True,True,False,False,False])

add_callout(sld, emu(0.3), emu(4.15), emu(8.85), emu(0.65),
            '这一页要传达',
            f'静态 \u03b8d 只对训练区有效。信道一漂，latent 出圈，模型就抓瞎\u2014\u2014除非让 \u03b8d 自己动。')

# ═══════════ Slide 4: 三条路线 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 4 \u00b7 别人怎么试图解决  |  三条路线 \u00b7 各卡各的')

cw = emu(2.7); ch = emu(3.0); gap = emu(0.15)
x0 = emu(0.3); y0 = emu(0.95)

# A
add_rect(sld, x0, y0, cw, ch, bdr=BLACK, bw=Pt(1))
add_txt(sld, x0+emu(0.1), y0+emu(0.05), cw-emu(0.2), emu(0.25),
        '路线 A \u00b7 多场景硬训', fs=11, bold=True, al=PP_ALIGN.CENTER)
add_rect(sld, x0+emu(0.15), y0+emu(0.32), cw-emu(0.3), Pt(0.8), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_ml(sld, x0+emu(0.15), y0+emu(0.4), cw-emu(0.3), emu(2.5),
    ['扩大 p_train 支撑集','','用多个信道条件联合训练','',
     '\u2717 OOD 落外面照样崩','','水下信道多维连续，穷举不了','\u2192 OOD 必崩'],
    fsizes=[9,3,10,3,10,3,9,10], bolds=[False,False,False,False,True,False,False,True])

# B
x1 = x0 + cw + gap
add_rect(sld, x1, y0, cw, ch, bdr=BLACK, bw=Pt(1))
add_txt(sld, x1+emu(0.1), y0+emu(0.05), cw-emu(0.2), emu(0.25),
        '路线 B \u00b7 CSI 调制 (ADJSCC)', fs=11, bold=True, al=PP_ALIGN.CENTER)
add_rect(sld, x1+emu(0.15), y0+emu(0.32), cw-emu(0.3), Pt(0.8), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_ml(sld, x1+emu(0.15), y0+emu(0.4), cw-emu(0.3), emu(2.5),
    ['Encoder \u2192 Channel \u2192 Decoder','',
     'Pilot \u2192 估计 \u0125 / SNR \u2192 调制网络','',
     '依赖 pilot \u00b7 只对离散 SNR 有效','',
     '水下退化不是标量能描述的','\u2192 高维信道无法用 CSI 概括'],
    fsizes=[9,3,10,3,9,3,9,10], bolds=[False,False,False,False,False,False,False,True])

# C
x2 = x1 + cw + gap
add_rect(sld, x2, y0, cw, ch, bdr=BLACK, bw=Pt(1))
add_txt(sld, x2+emu(0.1), y0+emu(0.05), cw-emu(0.2), emu(0.25),
        '路线 C \u00b7 CV 领域 TTT', fs=11, bold=True, al=PP_ALIGN.CENTER)
add_rect(sld, x2+emu(0.15), y0+emu(0.32), cw-emu(0.3), Pt(0.8), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_ml(sld, x2+emu(0.15), y0+emu(0.4), cw-emu(0.3), emu(2.5),
    ['图像 +雾/噪声 \u2192 旋转预测/MAE','',
     '代理任务在图像域设计','',
     '代理任务针对图像 corruption',
     f'与{LQ}信道扰动 latent{RQ}物理不对齐','',
     '\u2192 不能直接搬到 JSCC 上用'],
    fsizes=[9,3,10,3,9,9,3,10], bolds=[False,False,False,False,False,False,False,True])

add_callout(sld, emu(0.3), emu(4.1), emu(8.85), emu(0.7),
            '共同盲点',
            f'三条路径分别卡在覆盖不全、依赖 pilot、代理任务不对齐。'
            f'没有任何工作在 JSCC 体系内 + 无 pilot 条件下 + '
            f'对 OOD 信道实现参数级自适应\u2014\u2014这就是我们的切入点。')

# ═══════════ Slide 5: 自监督信号驱动 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 5 \u00b7 我的思路  |  用自监督信号驱动参数更新')

cy = emu(0.95); cbw = emu(1.85); cbh = emu(0.85)
items = [
    ('物理层', '信道 h 漂移\n散射\u2191 湍流\u2191'),
    ('信号层', "z' 分布偏移\n离开训练区"),
    ('表征层', 'latent 相关性下降\n从邻居猜自己变难'),
]
xps = [emu(0.2), emu(2.3), emu(4.4), emu(6.5)]
for i, (ti, desc) in enumerate(items):
    add_box(sld, xps[i], cy, cbw, cbh, text=f'{ti}\n{desc}', fs=9)
    add_arr(sld, xps[i]+cbw+emu(0.05), cy+emu(0.32), emu(0.3))
add_fbox(sld, xps[3], cy, cbw, cbh,
     ['可观测量','L_ssl 上升','= mask reconstruction 变难'],
     fsizes=[11,9,8], bolds=[True,False,False])

add_rect(sld, emu(0.5), emu(2.1), emu(8.45), emu(1.5), bdr=BLACK, bw=Pt(1))
add_txt(sld, emu(0.7), emu(2.2), emu(8.05), emu(0.35),
    '感知到漂移 \u2192 反传 \u2207_\u03c6 L_ssl \u2192 更新 adapter 参数 \u03c6_ada',
    fs=13, bold=True, al=PP_ALIGN.CENTER)
add_ml(sld, emu(0.7), emu(2.6), emu(8.05), emu(0.9),
    ['不需要 pilot \u00b7 不需要 ground truth \u00b7 不需要重训练',
     '让 \u03b8 在测试时动起来，追上 h 的漂移  =  参数级信道追踪'],
    fsizes=[10,11], bolds=[False,True], al=PP_ALIGN.CENTER)

add_caption(sld, '核心逻辑链：物理层漂移 \u2192 信号层偏移 \u2192 表征层可预测性下降 \u2192 自监督 loss 上升',
            t=emu(3.75))

add_callout(sld, emu(0.3), emu(4.05), emu(8.85), emu(0.7),
            '一句话方案',
            f'信道每漂一次，L_ssl 都会喊一声。听到喊叫就更新解码器 adapter，'
            f'让它记住新信道下 latent 长什么样。参数在线自适应就此建立。')

# ═══════════ Slide 6: 训练 vs 测试 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, f'STEP 6 \u00b7 训练 vs 测试  |  训练时{LQ}埋种子{RQ} \u00b7 测试时{LQ}发芽{RQ}')

# 左：训练
lw = emu(4.3)
add_rect(sld, emu(0.2), emu(0.9), lw, emu(3.2), bdr=BLACK, bw=Pt(1))
add_txt(sld, emu(0.3), emu(0.95), lw-emu(0.2), emu(0.25),
        '训练阶段 \u00b7 联合优化', fs=12, bold=True, al=PP_ALIGN.CENTER)
add_rect(sld, emu(0.4), emu(1.22), lw-emu(0.4), Pt(0.8), fill=BLACK, bdr=BLACK, bw=Pt(0))

ty = emu(1.4)
add_box(sld, emu(0.4), ty, emu(0.8), emu(0.45), text='Encoder', fs=8)
add_fbox(sld, emu(1.35), ty, emu(0.85), emu(0.45),
         ['Channel','多样采样'], fsizes=[8,7], bolds=[True,False])
add_box(sld, emu(2.35), ty, emu(0.7), emu(0.45), text='Decoder', fs=8)
add_box(sld, emu(3.2), ty, emu(0.45), emu(0.45), text='x\u0302', fs=11, bold=True)
add_box(sld, emu(3.75), ty, emu(0.5), emu(0.45), text='L_task\nSSIM', fs=7)
for x in [1.2, 2.2, 3.05, 3.65]:
    add_arr(sld, emu(x), ty+emu(0.13), emu(0.13))

add_box(sld, emu(1.2), emu(2.15), emu(1.1), emu(0.45), text='TTT Head\nMask+Predict', fs=8)
add_txt(sld, emu(0.95), emu(1.95), emu(0.3), emu(0.2), "z'", fs=8, clr=GRAY_M)
add_box(sld, emu(2.5), emu(2.2), emu(0.6), emu(0.35), text='L_ssl', fs=9)
add_fbox(sld, emu(0.8), emu(2.9), emu(2.6), emu(0.4),
         ['L_total = L_task + \u03bb \u00b7 L_ssl'], fsizes=[11], bolds=[True])

# 右：测试
rx = emu(4.7)
rw = emu(4.55)
add_rect(sld, rx, emu(0.9), rw, emu(3.2), bdr=BLACK, bw=Pt(1))
add_txt(sld, rx+emu(0.1), emu(0.95), rw-emu(0.2), emu(0.25),
        '测试阶段 \u00b7 TTT 触发', fs=12, bold=True, al=PP_ALIGN.CENTER)
add_rect(sld, rx+emu(0.2), emu(1.22), rw-emu(0.4), Pt(0.8), fill=BLACK, bdr=BLACK, bw=Pt(0))

ty2 = emu(1.4)
add_box(sld, rx+emu(0.2), ty2, emu(0.6), emu(0.45), text="z'", fs=10, bold=True)
add_box(sld, rx+emu(1.0), ty2, emu(0.9), emu(0.45), text='TTT Head\n(冻结)', fs=8)
add_box(sld, rx+emu(2.1), ty2, emu(0.7), emu(0.45), text='L_ssl\n> \u03c4 ?', fs=8)
for x in [rx+emu(0.8), rx+emu(1.9)]:
    add_arr(sld, x, ty2+emu(0.13), emu(0.13))

add_fbox(sld, rx+emu(1.0), emu(2.2), emu(1.8), emu(0.55),
         ['LoRA Adapter','\u03c6 \u2190 \u03c6 - \u03b1 \u2207L_ssl'], fsizes=[9,8], bolds=[True,False])
add_txt(sld, rx+emu(2.0), emu(2.0), emu(0.5), emu(0.2), '若是', fs=8, bold=True)
add_box(sld, rx+emu(3.0), emu(2.2), emu(1.1), emu(0.55), text='Decoder\n新 adapter 解码', fs=9)
add_box(sld, rx+emu(3.5), emu(3.0), emu(0.6), emu(0.45), text='x\u0302', fs=13, bold=True)

add_callout(sld, emu(0.2), emu(4.2), emu(8.95), emu(0.6),
            '埋种子 \u2192 发芽',
            f'训练时联合优化让梯度对齐\u2014\u2014埋种子。测试时沿 -\u2207L_ssl 走一小步\u2014\u2014发芽。没有联合训练，TTT 就是瞎更新。')

# ═══════════ Slide 7: 梯度对齐 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 7 \u00b7 为什么 TTT 能 work  |  梯度对齐 \u00b7 一图看懂')

add_ml(sld, emu(0.3), emu(0.9), emu(4.0), emu(3.8),
    ['直觉', '',
     '把 loss 想成参数空间里的地形。',
     'L_task 和 L_ssl 各画一张等高线图。', '',
     '联合训练的作用：',
     f'让两个地形的{LQ}下坡方向{RQ}在收敛点附近保持一致。', '',
     '充分条件:',
     'cos(\u2207_\u03c6 L_ssl, \u2207_\u03c6 L_task) > 0', '',
     '测试时看不见 L_task，',
     '但只要沿 -\u2207L_ssl 走一步，L_task 也会跟着降下去。', '',
     '底层原理:',
     '两 loss 共享 decoder 中间表征 \u03c6，',
     '共享的 \u2202\u03c6/\u2202\u03b8 让方向天然相关。'],
    fsizes=[8,3,10,10,3,10,10,3,8,10,3,10,10,3,8,10,10],
    bolds=[True,False,False,False,False,False,False,False,True,True,False,False,False,False,True,False,False])

# 右侧等高线
for rx_e, ry_e in [(2.0,1.3),(1.5,0.95),(0.9,0.6)]:
    e = sld.shapes.add_shape(MSO_SHAPE.OVAL,
        emu(6.8)-emu(rx_e/2), emu(2.6)-emu(ry_e/2), emu(rx_e), emu(ry_e))
    e.fill.background(); e.line.color.rgb = BLACK; e.line.width = Pt(1)
for rx_e, ry_e in [(2.0,1.3),(1.5,0.95),(0.9,0.6)]:
    e = sld.shapes.add_shape(MSO_SHAPE.OVAL,
        emu(6.95)-emu(rx_e/2), emu(2.75)-emu(ry_e/2), emu(rx_e), emu(ry_e))
    e.fill.background(); e.line.color.rgb = GRAY_M; e.line.width = Pt(1); e.line.dash_style = 3

d = sld.shapes.add_shape(MSO_SHAPE.OVAL, emu(6.75), emu(2.55), emu(0.1), emu(0.1))
d.fill.solid(); d.fill.fore_color.rgb = BLACK; d.line.fill.background()
add_txt(sld, emu(6.9), emu(2.45), emu(1.0), emu(0.2), 'L_task 最优', fs=8)
add_txt(sld, emu(4.8), emu(0.9), emu(2.5), emu(0.2), '\u2014 实线：L_task 等高线', fs=8)
add_txt(sld, emu(4.8), emu(1.1), emu(2.5), emu(0.2), '- - 虚线：L_ssl 等高线', fs=8)
add_txt(sld, emu(4.8), emu(4.0), emu(4.0), emu(0.2),
        '\u2192 两个下坡方向夹角小，沿虚线走，实线也在降', fs=9, bold=True)

# ═══════════ Slide 8: LoRA Adapter ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 8 \u00b7 Adapter 是什么  |  LoRA Adapter = 参数空间里的均衡器')

add_txt(sld, emu(2.2), emu(0.85), emu(1.2), emu(0.2),
        "latent z'", fs=10, bold=True, al=PP_ALIGN.CENTER)
add_box(sld, emu(1.8), emu(1.15), emu(1.7), emu(0.55),
        text='FFN (主干)\n\u03b8_d^main \u00b7 冻结', fs=10)
add_fbox(sld, emu(0.15), emu(1.15), emu(1.5), emu(0.55),
         ['LoRA: y = BAx','\u03c6_ada \u00b7 在线更新'], fsizes=[10,8], bolds=[True,False])
add_box(sld, emu(1.8), emu(2.0), emu(0.4), emu(0.35), text='+', fs=14, bold=True)
add_txt(sld, emu(1.65), emu(2.45), emu(0.8), emu(0.2), 'z_out', fs=10, bold=True, al=PP_ALIGN.CENTER)

add_box(sld, emu(0.15), emu(2.9), emu(2.1), emu(1.2),
        text='信道匹配时\n\nBA \u2248 0\nAdapter 不干预\n主干原样工作', fs=10)
add_fbox(sld, emu(2.45), emu(2.9), emu(2.1), emu(1.2),
         ['信道漂移后','','BA \u2260 0','TTT 让 adapter 出手','补偿 latent 分布偏移'],
         fsizes=[11,3,12,9,9], bolds=[True,False,True,False,False])

rx = emu(5.0)
add_ml(sld, rx, emu(0.9), emu(4.2), emu(3.8),
    ['类比', '',
     f'把 Adapter 想成一个{LQ}待命的补偿器{RQ}：',
     '平时不干活（BA \u2248 0），',
     '信道一漂它就出手（BA \u2260 0），',
     f'把 latent 从{LQ}漂移后{RQ}拉回{LQ}训练区{RQ}。', '',
     '数学形式:  y = FFN(x) + BAx',
     'A \u2208 R^(r\u00d7d), B \u2208 R^(d\u00d7r), r = 4~8', '',
     '参数量只占整个网络 3%，',
     '反传开销小，不会灾难性遗忘。'],
    fsizes=[8,3,10,10,10,10,3,10,9,3,10,10],
    bolds=[True,False,False,False,False,False,False,True,False,False,False,False])

add_callout(sld, rx, emu(3.8), emu(4.2), emu(0.7),
            '物理对应',
            f'传统通信里均衡器 E_\u0125 每帧根据 pilot 补偿信道。'
            f'本文里，Adapter 就是深度语义通信里的均衡器\u2014\u2014用参数化方式实现。')

# ═══════════ Slide 9: 推理流程 ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 9 \u00b7 测试时怎么跑  |  推理流程 \u00b7 一步步走一遍')

steps = [
    ('1', '收到 latent z\'', 'Encoder \u2192 Channel \u2192 Decoder 端'),
    ('2', '计算 L_ssl', 'Mask \u2192 TTT Head \u2192 MSE'),
    ('3', '判断：L_ssl > \u03c4 ?', '\u03c4 = 训练期 \u03bc + 2\u03c3'),
    ('4', 'TTT 循环 T=1~3 步', '\u03c6_ada \u2190 \u03c6_ada - \u03b1 \u2207_\u03c6 L_ssl'),
    ('5', '用新 adapter 解码', '同一份 z\' 走一遍 Decoder \u2192 x\u0302'),
]
for i, (num, ti, desc) in enumerate(steps):
    y = emu(0.95) + emu(i * 0.7)
    c = sld.shapes.add_shape(MSO_SHAPE.OVAL, emu(0.4), y, emu(0.38), emu(0.38))
    c.fill.solid(); c.fill.fore_color.rgb = BLACK; c.line.fill.background()
    add_txt(sld, emu(0.4), y+emu(0.03), emu(0.38), emu(0.32),
            num, fs=14, bold=True, clr=WHITE, al=PP_ALIGN.CENTER)
    if i == 3:
        add_fbox(sld, emu(0.95), y, emu(4.8), emu(0.48),
                 [f'{ti}    |    {desc}'], fsizes=[10], bolds=[True])
    else:
        add_box(sld, emu(0.95), y, emu(4.8), emu(0.48),
                text=f'{ti}    |    {desc}', fs=9)

add_txt(sld, emu(6.0), emu(2.4), emu(1.5), emu(0.3),
        '否 \u2192 跳过 TTT', fs=10, bold=True, clr=GRAY_M)
add_txt(sld, emu(6.0), emu(2.7), emu(2.0), emu(0.25),
        '信道匹配，无需更新', fs=9, clr=GRAY_M)
add_txt(sld, emu(1.5), emu(3.15), emu(1.0), emu(0.25), '是 \u2193', fs=10, bold=True)

add_caption(sld, 'Algorithm 1 \u00b7 五步走完整推理流程', t=emu(4.4))
add_callout(sld, emu(0.3), emu(4.65), emu(8.85), emu(0.45),
            '四个关键点',
            '\u2460门控触发  \u2461少步梯度 T=1~3  \u2462只动 Adapter 3%  \u2463同帧完成 SSL+解码')

# ═══════════ Slide 10: Gate x TTT ═══════════
sld = prs.slides.add_slide(BLANK)
add_header(sld, 'STEP 10 \u00b7 与 Gate 的关系  |  Gate \u00d7 TTT \u00b7 正交互补')

# 坐标轴
add_rect(sld, emu(1.0), emu(3.8), emu(7.3), Pt(1.5), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_rect(sld, emu(1.0), emu(0.9), Pt(1.5), emu(2.9), fill=BLACK, bdr=BLACK, bw=Pt(0))
add_txt(sld, emu(7.5), emu(3.85), emu(1.5), emu(0.2), '输入 x 复杂度', fs=9, bold=True)
add_txt(sld, emu(0.2), emu(0.9), emu(0.8), emu(0.2), '信道 h 漂移', fs=9, bold=True)

# 背景
add_rect(sld, emu(1.15), emu(1.05), emu(7.0), emu(2.6), fill=GRAY_BG, bdr=GRAY_L, bw=Pt(0.5))

# Gate 横条
add_rect(sld, emu(1.15), emu(3.45), emu(7.0), emu(0.25), fill=WHITE, bdr=BLACK, bw=Pt(0.8))
add_txt(sld, emu(3.0), emu(3.47), emu(3.5), emu(0.2),
        'Gate \u00b7 覆盖不同输入复杂度', fs=9, bold=True, al=PP_ALIGN.CENTER)

# TTT 竖条
add_rect(sld, emu(0.75), emu(1.05), emu(0.25), emu(2.6), fill=WHITE, bdr=BLACK, bw=Pt(0.8))
add_txt(sld, emu(0.1), emu(2.0), emu(0.7), emu(0.35),
        'TTT\n信道漂移', fs=7, bold=True, al=PP_ALIGN.CENTER)

# 四象限
add_txt(sld, emu(1.6), emu(1.2), emu(2.8), emu(0.6),
        '简单输入 \u00b7 信道漂\n\u2192 TTT 起作用', fs=10, al=PP_ALIGN.CENTER)
add_txt(sld, emu(5.2), emu(1.2), emu(2.8), emu(0.6),
        '复杂输入 \u00b7 信道漂\n\u2192 Gate + TTT 同时起作用', fs=10, al=PP_ALIGN.CENTER)
add_txt(sld, emu(1.6), emu(2.6), emu(2.8), emu(0.6),
        '简单输入 \u00b7 信道稳\n\u2192 都不动，纯净通道', fs=10, al=PP_ALIGN.CENTER)
add_txt(sld, emu(5.2), emu(2.6), emu(2.8), emu(0.6),
        '复杂输入 \u00b7 信道稳\n\u2192 Gate 起作用', fs=10, al=PP_ALIGN.CENTER)

add_caption(sld, 'Gate 处理横轴（输入复杂度），TTT 处理纵轴（信道漂移）\u2014\u2014二者正交', t=emu(4.0))

add_callout(sld, emu(0.3), emu(4.25), emu(8.85), emu(0.65),
            '一句话总结',
            f'JSCC 静态参数 \u03b8d 无法追随信道漂移。本文通过联合训练让 SSL 梯度与主任务对齐，'
            f'测试时用 LoRA adapter 在线更新追踪漂移\u2014\u2014用参数化方式重新实现了传统通信中均衡器的角色。')


# ═══════════ 保存 ═══════════
out = r'E:\Desktop\开题内容\创新点三_TTT故事.pptx'
prs.save(out)
print(f'Done: {out}  ({len(prs.slides)} slides)')
