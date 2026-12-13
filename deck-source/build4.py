import html, json, shutil
from pathlib import Path
import hl2

HERE = Path(__file__).parent
ROOT = HERE / "deck"
SL = ROOT / "project" / "slides"
RES = json.loads((HERE / "colab_results.json").read_text())
RUN = json.loads((HERE / "run_data.json").read_text())
SH = json.loads((HERE / "shapes.json").read_text())
CODE = json.loads((HERE / "code.json").read_text())
shutil.rmtree(SL); SL.mkdir()

WRAP = {
    '    model = models.Sequential([layers.Input(INPUT_SHAPE)], name="mri_subtype_cnn")':
    '    model = models.Sequential([layers.Input(INPUT_SHAPE)],\n                              name="mri_subtype_cnn")',
    '        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))':
    '        model.add(layers.Conv2D(filters, 3, padding="same",\n                                use_bias=False))',
    '        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)':
    '        x = layers.Conv2D(filters, 3, padding="same",\n                          activation="relu")(x)',
    '    outputs = {task: layers.Dense(len(names), activation="softmax", name=task)(x)':
    '    outputs = {task: layers.Dense(len(names), activation="softmax",\n                                  name=task)(x)',
    '    return models.Model(inputs, outputs, name="shared_multitask_cnn")':
    '    return models.Model(inputs, outputs,\n                        name="shared_multitask_cnn")'}
for k in ("b-model", "m-model"):
    for a, b in WRAP.items():
        CODE[k] = CODE[k].replace(a, b)
oc = CODE["o-curves"].split("\n\n", 1)
CODE["o-plot"], CODE["o-report"] = oc[0], oc[1]

B = "/_blob/"
IMG = {k: B + v for k, v in {
    "samples": "9b5147a32680002451936220df6e4d00", "counts": "7b3628d3d4977fd52402579101f5cc89",
    "pre": "58a6630c3a9ecdf411e3675d672d229c", "conv": "1fac4977c0079b8a87bf212075a1328c",
    "cur_modality": "58f353b6a2bfdbe36ccdbd8353ee3185", "cur_ct_tumor": "64d7b997bff792db3e163be52cd2862a",
    "cur_mri_tumor": "25725a4cda83e697c6734c6137967937", "cur_mri_subtype": "76074178c7e5d62f4c0cdc70325c65d9",
    "cur_shared": "3463ba589a92cabfd1ce73a3173a2f92",
    "cm_modality": "4983477d47613bbceb86add2cef4e735", "cm_ct_tumor": "301fb114aff7f042f6c48863865057f5",
    "cm_mri_tumor": "d91fbafb26a39ab7ccacc7d8e65cd3f4", "cm_mri_subtype": "7f412f366054572dfc687fe97650cd72",
    "cm_compare": "f4a3842d4d92ad8314bc4d9c37e9ac62", "bar": "10ad6fe8241a867e9e54b1dea12b86e4",
    "grid": "9c962722c4015a141da84c6c52818c15", "log": "545075335e91169d8c8820bebdc7568b"}.items()}

CH = 14.4  # JetBrains Mono 24px advance


def pre(code, fs=24):
    n = code.strip("\n").count("\n") + 1
    assert n <= 21, (n, code[:50])
    h, _ = hl2.hl(code)
    st = f' style="font-size:{fs}px"' if fs != 24 else ""
    return f'<pre class="code"{st}>{h}</pre>'


def code_w(code, fs=24):
    return int(max(map(len, code.strip("\n").split("\n"))) * fs * 0.6 + 72)


def code_h(code, fs=24):
    return (code.strip("\n").count("\n") + 1) * fs * 1.3 + 50


AVAIL = 1080 - 64 - 108 - 140 - 28  # below the title


def esc(t):
    return html.escape(t, quote=False)


PEOPLE = [
    ("Khaled Ghoneim", "خالد محمد احمد حسن غنيم", "Setup, dataset and labels"),
    ("Omar Ali", "عمر على عبدالراضي جادالله", "Preprocessing, split, evaluation"),
    ("Ahmed Faraj", "أحمد السيد عبده على فرج", "How a CNN works · modality model"),
    ("Ahmed Abdallah", "أحمد عبدالله السيد عبدالله", "CT tumor model"),
    ("Ahmed Essam", "أحمد عصام شحاتة منصور", "MRI tumor model"),
    ("Bassem Essam", "باسم عصام عمر جمال عزوم", "MRI subtype model"),
    ("Mohamed Adel", "محمد عادل عبده حجاج", "Shared multi-task model"),
    ("Mostafa El-Bashir", "مصطفى محمد البشير مصطفى احمد", "Comparison, cascade, conclusion"),
]
SLIDES = []


def slide(sid, body, notes, cls="", part=None, footer=True):
    c = f' class="{cls}"' if cls else ""
    who = PEOPLE[part - 1][0] if part else "Group 11"
    f = (f'<p class="foot">Brain scan classification with CNNs · {esc(who)}</p><p class="pnum"></p>'
         if footer else "")
    SLIDES.append(sid)
    (SL / f"{sid}.html").write_text(
        f'<section id="{sid}"{c} data-transition="fade">\n{body}\n{f}\n<aside>{esc(notes)}</aside>\n</section>\n')


def head(part, title):
    eb = f"Part {part} · {PEOPLE[part-1][0]}" if part else "Overview"
    return (f'<div class="head"><p class="eyebrow"><x-icon name="Activity"></x-icon>{esc(eb)}</p>'
            f'<h2>{esc(title)}</h2></div>')


def pts(items, cls=""):
    li = []
    for x in items:
        ic, t = x.split("|", 1)
        assert "<b>" in t, t
        li.append(f'<li><x-icon name="{ic}"></x-icon><span>{t}</span></li>')
    style = f' style="grid-template-columns: repeat({len(items)}, 1fr)"' if cls == "grid" else ""
    if cls == "big":
        style = ' style="font-size:40px; gap:48px; margin-top:32px"'
        li = [x.replace('<x-icon ', '<x-icon style="width:46px; height:46px" ') for x in li]
    return f'<ul class="pts {cls}"{style}>{"".join(li)}</ul>'


def img(key, alt, cls="fig", w=None):
    st = f' style="width:{w}px"' if w else ""
    return f'<img class="{cls}" src="{IMG[key]}" alt="{esc(alt)}"{st}>'


def code_slide(part, sid, title, items, code, notes, above=""):
    """Side layout when the code is narrow enough, otherwise points in a grid above the code."""
    room = AVAIL - (92 if above else 0)
    for fs in (28, 26, 24):
        left = 1680 - 48 - code_w(code, fs)
        if left >= 420 and code_h(code, fs) <= room:
            left = min(left, 600)
            body = (head(part, title) + above +
                    f'<div class="split" style="grid-template-columns:{left}px 1fr">{pts(items)}{pre(code, fs)}</div>')
            break
        if code_w(code, fs) <= 1680 and code_h(code, fs) + 118 <= room:
            body = head(part, title) + above + pts(items, "grid") + pre(code, fs)
            break
    else:
        raise SystemExit(f"no fit {sid}")
    slide(sid, body, notes, "", part)


def fig_below(part, sid, title, key, alt, items, notes, w):
    body = head(part, title) + f'<div class="figwrap">{img(key, alt, w=w)}</div>' + pts(items, "grid")
    slide(sid, body, notes, "", part)


def fig_side(part, sid, title, key, alt, items, notes, w):
    body = (head(part, title) +
            f'<div class="split mid" style="grid-template-columns:{w}px 1fr">{img(key, alt, w=w)}{pts(items)}</div>')
    slide(sid, body, notes, "", part)


def pct(task, key, model="independent"):
    return f'{RES[model][task][key]*100:.1f}%'


HEADS = sorted(["modality", "ct_tumor", "mri_tumor", "mri_subtype"])  # Keras orders dict outputs by key
SHOWN = {"Conv2D", "MaxPooling2D", "GroupNormalization", "GlobalAveragePooling2D", "Dense"}


def summary(name):
    rows, h = [], 0
    for typ, shp, p in SH[name]["layers"]:
        if typ not in SHOWN:
            continue
        label = typ
        if name == "shared" and typ == "Dense" and shp[0] <= 3:
            label = f"Dense · {HEADS[h]}"; h += 1
        rows.append(f'<tr><td>{label}</td><td>{"×".join(map(str, shp))}</td><td>{p:,}</td></tr>')
    note = f'<p class="tnote">Total params: <b>{SH[name]["params"]:,}</b> · Dropout / Activation rows hidden</p>'
    return (f'<div class="col"><table class="summ"><tr><th>Layer (type)</th><th>Output shape</th><th>Param #</th></tr>'
            f'{"".join(rows)}</table>{note}</div>')


def model_slide(part, sid, title, items, code, name, notes):
    body = (head(part, title) + (pts(items, "grid") if items else "") +
            f'<div class="split mdl">{pre(code)}{summary(name)}</div>')
    slide(sid, body, notes, "", part)


def report(task, model="sep"):
    rows = "".join(f'<tr><td>{c}</td><td>{p:.2f}</td><td>{r:.2f}</td><td>{f:.2f}</td><td>{n}</td></tr>'
                   for c, p, r, f, n in RUN["report"][model][task])
    return (f'<table class="rep"><tr><th>class</th><th>precision</th><th>recall</th><th>f1</th><th>support</th></tr>'
            f'{rows}</table>')


def result_slide(part, sid, title, task, items, notes):
    n = RES["test_counts"][task]
    kp = "".join(f'<div class="kpi"><p class="kv">{v}</p><p class="kl">{l}</p></div>'
                 for v, l in ((pct(task, "accuracy"), "test accuracy"), (pct(task, "macro_f1"), "macro-F1"),
                              (f"{n:,}", "test images")))
    ev = {"modality": "f-result", "ct_tumor": "a-result", "mri_tumor": "e-result"}.get(task)
    evc = pre(CODE[ev]) if ev else ""
    body = (head(part, title) +
            f'<div class="res">{img("cm_" + task, f"Confusion matrix of the {task} model on the test set", "cm")}'
            f'<div class="col"><div class="kpis">{kp}</div>{report(task)}{evc}{pts(items)}</div></div>')
    slide(sid, body, notes, "", part)


def curves_slide(part, sid, title, task, items, notes):
    fig_below(part, sid, title, "cur_" + task, f"Training and validation curves of the {task} model", items, notes, w=1380)


# ================================================================ overview
STEPS = ('<ol class="steps">'
         '<li><x-icon name="Search"></x-icon><p><b>A brain scan goes in</b><br>one CT or MRI slice</p></li>'
         '<li><x-icon name="Lightning"></x-icon><p><b>CNNs read it</b><br>modality → tumor → type</p></li>'
         '<li><x-icon name="CheckCircle"></x-icon><p><b>An answer comes out</b><br>e.g. MRI · Tumor · glioma</p></li>'
         '</ol>')
slide("cover", f"""<div class="cover">
<div class="cover-l">
<p class="eyebrow"><x-icon name="Activity"></x-icon>Computer Vision · Group 11 · Level 4 CS</p>
<h1>Brain scan classification with CNNs</h1>
<p class="lead">Five CNNs in TensorFlow / Keras, trained on Google Colab.</p>
</div>
<div class="cover-r cover-img"><img src="/_blob/345e8df7cf6d9f06f4ce5a5facf1e644" alt="Wireframe brain artwork"><p class="credit">Artwork: Google DeepMind · Unsplash</p></div>
</div>""", "Khaled opens: what we built and on what data.",
      "cover-slide", footer=False)

rows = "".join(f'<tr><td class="n">{i}</td><td>{esc(e)}</td><td lang="ar" dir="rtl">{a}</td><td>{esc(t)}</td></tr>'
               for i, (e, a, t) in enumerate(PEOPLE, 1))
slide("team", f"""{head(None, "Eight parts, one notebook")}
<table class="team"><tr><th style="width:6%">#</th><th style="width:22%">Member</th><th style="width:32%">الاسم</th><th style="width:40%">Topic</th></tr>{rows}</table>""",
      "Who presents what. Each of us shows a piece of the real notebook code.")

slide("pipeline", f"""{head(1, "Four questions, asked in order")}
<div class="flow">
<div class="box b-in"><h3>Brain scan</h3><p class="small">grayscale 128×128</p></div>
<div class="box b-mod"><h3>Modality CNN</h3><p class="small">CT or MRI?</p></div>
<div class="box b-ct"><h3>CT tumor CNN</h3><p class="small">Healthy · Tumor</p></div>
<div class="box b-mri"><h3>MRI tumor CNN</h3><p class="small">Healthy · Tumor</p></div>
<div class="box b-sub"><h3>MRI subtype CNN</h3><p class="small">glioma · meningioma · pituitary</p></div>
<x-connector class="ln" x1="300" y1="290" x2="400" y2="290" head="end"></x-connector>
<x-connector class="ln" x1="700" y1="290" x2="820" y2="110" route="elbow" head="end"></x-connector>
<x-connector class="ln" x1="700" y1="290" x2="820" y2="470" route="elbow" head="end"></x-connector>
<x-connector class="ln" x1="1160" y1="470" x2="1260" y2="470" head="end"></x-connector>
<p class="tag t-ct">CT</p><p class="tag t-mri">MRI</p><p class="tag t-tum">Tumor</p>
</div>
{pts(["Users|Built twice: <b>4 separate CNNs</b> vs. <b>1 shared CNN</b> with 4 heads",
      "Chart|Both scored on the <b>same test set</b>"], "grid")}""",
      "The whole project in one picture: first the modality, then a tumor check for that modality, and for MRI tumors the subtype.",
      part=1)

# ================================================================ Khaled
fig_side(1, "k-data", "The data: 2D CT and MRI slices", "samples",
         "One sample per class: CT healthy, CT tumor, MRI healthy, glioma, meningioma, pituitary",
         ["Database|Source: <b>Kaggle</b> brain tumor CT + MRI dataset",
          "Search|<b>2D slices</b> (JPG / PNG), not 3D volumes",
          "Chart|<b>6 kinds</b> of image: CT and MRI, healthy and tumor, 3 tumor types",
          "Key|Labels come from <b>folder</b> and <b>file names</b>"],
         "One real image per class from the dataset. The models are never told CT or MRI: they predict it.", w=900)

fig_side(1, "k-counts", "Class balance", "counts", "Bar chart of images per class",
         ["Check|<b>9,618</b> images: CT 4,618 · MRI 5,000",
          "Warning|MRI is <b>uneven</b>: 3,000 tumor vs 2,000 healthy",
          "Warning|Subtypes uneven; <b>587</b> tumors have no subtype",
          "Lightbulb|Fix: <b>class weights</b> + report <b>macro-F1</b>"],
         "Modality and CT are balanced. MRI has more tumor than healthy images and the subtypes are uneven, which is why we use class weights and macro-F1.",
         w=980)

code_slide(1, "k-setup", "Setup: one seed, one image size", [
    "Key|<b>SEED = 42</b> everywhere → repeatable runs",
    "Settings|Every image → <b>128×128×1</b>",
    "Cloud|Dataset downloaded with <b>kagglehub</b>",
    "Book|<b>CLASS_NAMES</b> defines the four tasks"], CODE["k-setup"],
    "Fixed seed so every run gives the same split and similar weights. The four tasks are defined once in CLASS_NAMES and every later cell reads from it.")

code_slide(1, "k-records-1", "One record per image: labels + masks", [
    "Database|Folder name → <b>Healthy / Tumor</b>",
    "Check|<b>mask = 1</b> → this label applies",
    "Lock|CT images <b>never train</b> MRI heads"], CODE["k-records-1"],
    "Every image gets all four labels, but a mask says which ones are real. Modality always applies; only one of the two tumor tasks applies.")

code_slide(1, "k-records-2", "Subtype comes from the file name", [
    "Search|File name starts with <b>glioma / meningioma / pituitary</b>",
    "Warning|No prefix → <b>unmatched</b>, mask stays 0",
    "Link|<b>split_label</b> is reused by the split"], CODE["k-records-2"],
    "The dataset has no subtype folders, so the subtype is read from the file name. 587 MRI tumor images have no known prefix and are left out of the subtype task only.")

# ================================================================ Omar
fig_below(2, "o-pre", "Preprocessing: what the CNN actually sees", "pre",
          "Original MRI, the 128 by 128 grayscale version, and an 8 by 8 patch of pixel values between 0 and 1",
          ["Settings|Color → <b>grayscale</b>, resized to <b>128×128</b>",
           "Lightning|Pixels ÷ 255 → values <b>0 to 1</b>",
           "Search|To the CNN an image is a <b>grid of numbers</b>"],
          "Left: original file. Middle: what goes into the model. Right: the actual numbers inside the orange square.", w=1560)

tr, va, te = 6140, 1545, 1933
tot = tr + va + te
bar = (f'<div class="bar"><div class="seg s-tr" style="width:{tr/tot*100:.1f}%"><p class="seg-t">Train 6,140</p></div>'
       f'<div class="seg s-va" style="width:{va/tot*100:.1f}%"><p class="seg-t">Val 1,545</p></div>'
       f'<div class="seg s-te" style="width:{te/tot*100:.1f}%"><p class="seg-t">Test 1,933</p></div></div>')
code_slide(2, "o-split", "One split for all five models", [
    "Chart|<b>64%</b> train · <b>16%</b> val · <b>20%</b> test",
    "Check|<b>Stratified</b>: every class in every part",
    "Lock|Same file hash → <b>same side</b> (no leaks)"], CODE["o-split"],
    "Two StratifiedGroupKFold cuts: first 20% test, then 20% of the rest for validation. Groups are file hashes, so an exact duplicate image can never be in train and test at the same time.",
    above=bar)

code_slide(2, "o-helpers", "Shared helpers", [
    "Settings|<b>read_image</b>: grayscale, 128×128, 0 to 1",
    "Check|<b>load_task_data</b>: only images whose mask is 1",
    "ThumbsUp|<b>balanced_weights</b>: rare classes count more",
    "Clock|<b>early_stopping</b>: watch val_loss, keep the best"], CODE["o-helpers"],
    "These helpers are shared by every model part. restore_best_weights keeps the epoch with the lowest validation loss, not the last one.")

slide("o-curves", head(2, "Reading training: loss curves") +
      f'<div class="split" style="grid-template-columns:auto 1fr">{pre(CODE["o-plot"])}' + pts([
    "Chart|<b>Train loss</b> falls as the model learns",
    "Search|<b>Validation loss</b>: images it never trained on",
    "Warning|Val rises while train falls → <b>overfitting</b>"]) + '</div>' +
      f'<div class="figwrap">{img("cur_mri_tumor", "Example: MRI tumor model loss and accuracy curves, validation loss rising after epoch 15", w=1020)}</div>',
      "We plot both curves after every training run. The example below is the MRI tumor model: validation loss starts rising after epoch 15. Each model part shows its own curves.",
      "", part=2)

code_slide(2, "o-report", "Scoring on the test set", [
    "Search|<b>Precision</b>: of the predicted X, how many were X",
    "CheckCircle|<b>Recall</b>: of the real X, how many we found",
    "Chart|<b>Macro-F1</b>: average F1, every class counts the same",
    "Lock|Test set used <b>once</b>, at the end"], CODE["o-report"],
    "Accuracy alone hides mistakes on small classes, so we also report macro-F1. The plotting lines of the matrix are shortened here.")

# ================================================================ Faraj
fig_below(3, "f-conv", "What one convolution layer does", "conv",
          "A brain MRI, a 3 by 3 vertical edge filter, the feature map after convolution and ReLU, and after 2 by 2 max pooling",
          ["Search|A <b>3×3 filter</b> slides over the image",
           "Lightning|<b>ReLU</b> keeps the strong responses (edges)",
           "Settings|<b>MaxPool 2×2</b> halves the size",
           "Lightbulb|The CNN <b>learns</b> its filters from data"],
          "Here the filter is set by hand to find vertical edges, to show the idea. In our models Conv2D learns 32 to 128 such filters per layer.",
          w=1680)

model_slide(3, "f-model", "Modality model: CT or MRI", [
    "Settings|3 blocks: <b>32 → 64 → 128</b> filters",
    "Lightning|<b>10 epochs</b> · batch 64 · lr 1e-3"], CODE["f-model"], "modality",
    "Each block is a 3x3 convolution then max-pooling, so the image shrinks while the number of filters grows. The table is the Keras model.summary of this model.")

code_slide(3, "f-train", "The training recipe", [
    "Settings|<b>Adam</b> optimizer + <b>cross-entropy</b> loss",
    "ThumbsUp|<b>class_weight</b> from the train labels",
    "Clock|<b>Early stopping</b> keeps the best epoch",
    "Users|Same recipe for <b>all 3 other</b> task models"], CODE["f-train"],
    "The CT, MRI tumor and subtype parts use this same function; only the task name and config change.")

slide("f-run", head(3, "Training running on Colab (T4 GPU)") +
      f'<div class="figwrap">{img("log", "Colab output of model.fit for the modality model: epochs 1 to 9 with accuracy, loss, val_accuracy and val_loss", "shot", w=1440)}</div>' +
      pts(["Clock|<b>~3 s per epoch</b> on the GPU",
           "Chart|val_accuracy <b>0.98 → 0.99</b>",
           "CheckCircle|Early stopping ended at <b>epoch 9</b>"], "grid"),
      "A real screenshot of our run on Colab. 96 steps per epoch = 6,140 training images / batch 64. The first epoch takes longer (24 s) because the GPU warms up.",
      "", part=3)

curves_slide(3, "f-curves", "Modality: learning curves", "modality", [
    "CheckCircle|Best epoch <b>7</b> of 9",
    "Chart|Val accuracy <b>≈99%</b> from epoch 3",
    "ThumbsUp|Train ≈ validation → <b>no overfitting</b>"],
    "An easy task: train and validation curves stay together.")

result_slide(3, "f-result", "Modality: test results", "modality", [
    "Check|Only <b>14 of 1,933</b> images wrong"],
    "Rows are the true class, columns the prediction. The diagonal is correct.")

# ================================================================ Abdallah
model_slide(4, "a-model", "CT tumor model: healthy or tumor", [
    "Settings|Smallest net: <b>16 → 32 → 64</b>, no padding",
    "Lightning|<b>25 epochs</b> · batch 32 · lr 1e-3"], CODE["a-model"], "ct_tumor",
    "A lighter model for CT, about 25k parameters. Without padding each convolution trims 2 pixels: 126, then 61, then 28.")

curves_slide(4, "a-curves", "CT tumor: learning curves", "ct_tumor", [
    "Warning|Best epoch = <b>last epoch (25)</b>",
    "Chart|Validation loss <b>still falling</b>",
    "Lightbulb|<b>More epochs</b> would likely help"],
    "Loss is still falling at epoch 25, so the run was cut by the epoch limit, not by early stopping.")

result_slide(4, "a-result", "CT tumor: test results", "ct_tumor", [
    "Warning|<b>59 tumors</b> called healthy: the costly error"],
    "In a medical setting a missed tumor (false negative) is worse than a false alarm. Recall of the Tumor class is 0.87.")

# ================================================================ Essam
model_slide(5, "e-model", "MRI tumor model: healthy or tumor", [
    "Settings|<b>32 → 64 → 128</b> + <b>Dropout 0.2</b> between blocks",
    "Lightning|<b>25 epochs</b> · batch 32 · lr 1e-3"], CODE["e-model"], "mri_tumor",
    "Same depth as the modality model, with light dropout between blocks to limit overfitting.")

curves_slide(5, "e-curves", "MRI tumor: learning curves", "mri_tumor", [
    "Warning|After epoch 15, <b>val loss rises</b>",
    "Search|Classic sign of <b>overfitting</b>",
    "CheckCircle|Early stopping <b>kept epoch 15</b>"],
    "Training loss keeps falling, validation loss goes up: the model starts memorising. restore_best_weights brings back epoch 15.")

result_slide(5, "e-result", "MRI tumor: test results", "mri_tumor", [
    "Warning|<b>81 healthy</b> scans called tumor"],
    "Healthy recall is only 0.79: the model leans towards Tumor, the bigger class.")

# ================================================================ Bassem
model_slide(6, "b-model", "MRI subtype model: three tumor types", [
    "Settings|Blocks built in a loop + <b>GroupNorm</b>",
    "Lightning|<b>30 epochs</b> · batch 16 · lr 5e-4"], CODE["b-model"], "mri_subtype",
    "Only MRI tumor images with a known subtype train this model, about 2,400 images. use_bias is off because the normalization that follows has its own shift.")

slide("b-fix", head(6, "The fix: BatchNorm → GroupNorm") + pts([
    "Warning|<b>Before</b>: BatchNormalization → the model predicted <b>one class</b> for every test image",
    "Search|<b>Why</b>: BatchNorm uses batch statistics in training, running averages at test time",
    "Lightbulb|<b>Small batches (16)</b> → those two differ a lot",
    "CheckCircle|<b>After</b>: GroupNormalization(groups=8) normalises <b>each image alone</b>",
    "ThumbsUp|Result: <b>same behaviour</b> in training and testing"], "big"),
      "The old model collapsed to a single class. GroupNorm does not depend on the batch, so train and test behave the same.",
      "", part=6)

curves_slide(6, "b-curves", "MRI subtype: learning curves", "mri_subtype", [
    "CheckCircle|Best epoch <b>29</b> of 30",
    "Chart|Val accuracy <b>43% → 88%</b>",
    "Lightbulb|Small lr (5e-4) → <b>slow but steady</b>"],
    "Three classes start near chance (33%). Validation loss is still falling near the end.")

result_slide(6, "b-result", "MRI subtype: test results", "mri_subtype", [
    "Warning|Glioma recall only <b>0.72</b> (28 → meningioma)"],
    "Pituitary is almost always right. Glioma is the hardest class and is mostly confused with meningioma.")

# ================================================================ Mohamed Adel
model_slide(7, "m-model", "Shared model: one trunk, four heads", None, CODE["m-model"], "shared",
    "Functional API: one feature extractor, and a dictionary of four softmax heads. Keras lists the heads alphabetically in the summary.")

code_slide(7, "m-masks", "Masks become sample weights", [
    "Lock|Mask 0 → <b>weight 0</b> → no learning",
    "ThumbsUp|<b>Balanced</b> class weights per head",
    "Chart|Small heads get a larger <b>loss weight</b>"], CODE["m-masks"],
    "A CT image passes through all four heads, but its weight on the MRI heads is zero, so it teaches them nothing. Loss weight = total images / images that apply.")

code_slide(7, "m-train", "Training all four heads at once", [
    "Settings|<b>One loss per head</b>, as a dictionary",
    "Lock|<b>sample_weight</b> carries the masks",
    "Check|Validation masks as the <b>3rd item</b>",
    "Lightning|<b>lr 5e-4</b> · batch 32"], CODE["m-train"],
    "Total loss is the weighted sum of the four head losses. Two long lines are wrapped here to fit the slide.")

fig_side(7, "m-curves", "Shared model: loss curve", "cur_shared", "Training and validation loss of the shared model",
         ["CheckCircle|Best epoch <b>22</b> of 25",
          "Chart|Plotted: the <b>total loss</b> of all 4 heads",
          "Warning|Val loss is <b>noisy</b>: 4 tasks at once"],
         "Only the total loss is plotted for the shared model, the weighted sum over the four heads.", w=1000)

# ================================================================ Mostafa
TL = {"modality": "Modality", "ct_tumor": "CT tumor", "mri_tumor": "MRI tumor", "mri_subtype": "MRI subtype"}
trs = ""
for t in TL:
    a, b = RES["independent"][t]["macro_f1"], RES["shared_multitask"][t]["macro_f1"]
    trs += (f'<tr><td>{TL[t]}</td><td>{pct(t, "accuracy")}</td><td class="sep">{a*100:.1f}%</td>'
            f'<td>{pct(t, "accuracy", "shared_multitask")}</td><td class="shr">{b*100:.1f}%</td><td class="up">+{(b-a)*100:.1f}</td></tr>')
slide("s-compare", head(8, "Separate CNNs vs. one shared CNN") +
      f'<table class="cmp"><tr><th>Task</th><th>Separate acc</th><th>Separate F1</th><th>Shared acc</th><th>Shared F1</th><th>Δ F1</th></tr>{trs}</table>' +
      pre(CODE["s-compare"], "big"),
      "Same split and same test set for both. The shared model is better on every task.", "", part=8)

fig_below(8, "s-cm", "Confusion matrices side by side", "cm_compare",
          "Eight confusion matrices: top row separate models, bottom row shared model",
          ["Chart|Top: <b>separate</b> · bottom: <b>shared</b>",
           "CheckCircle|CT missed tumors <b>59 → 15</b>",
           "CheckCircle|MRI false alarms <b>81 → 7</b>"],
          "Lighter off-diagonal cells in the bottom row = fewer mistakes.", w=1320)

slide("s-bar", head(8, "The shared model wins every task") +
      f'<div class="split mid" style="grid-template-columns:720px 1fr">{img("bar", "Bar chart of test macro-F1 per task: separate 0.99, 0.91, 0.88, 0.85; shared 1.00, 0.98, 0.97, 0.91", w=720)}{pre(CODE["s-bar"].replace('f"{sep[i]:.2f}", ha', 'f"{sep[i]:.2f}",\n             ha').replace('f"{shr[i]:.2f}", ha', 'f"{shr[i]:.2f}",\n             ha'))}</div>',
      "Biggest gains on the harder tasks: MRI tumor from 0.88 to 0.97 and CT tumor from 0.91 to 0.98. One trunk trained on all 6,140 images learns better features than four small models that each see part of the data.",
      "", part=8)

code_slide(8, "s-cascade", "Prediction cascade", [
    "Search|<b>Modality</b> first",
    "Link|Then <b>that modality's</b> tumor model",
    "Check|Subtype only for an <b>MRI tumor</b>",
    "Users|<b>Same code</b> for both model sets"], CODE["s-cascade"],
    "cascade takes a function that answers one task. For separate models it calls the right model; for the shared model it reads the right head.")

fig_side(8, "s-grid", "The cascade on 8 random test images", "grid",
         "Eight test scans with true and predicted paths; seven correct, one CT tumor predicted as healthy",
         ["CheckCircle|<b>7 of 8</b> paths fully correct",
          "Warning|1 miss: <b>CT tumor → healthy</b>",
          "Search|Same error as the <b>CT confusion matrix</b>"],
         "Separate models, 8 random test images. The miss is a CT tumor called healthy, the most common CT error.", w=1180)

code_slide(8, "s-grid-code", "How the picture is made", [
    "Check|<b>true_path()</b> builds the real answer",
    "Search|<b>predicted_path()</b> joins the cascade output",
    "Warning|Images with <b>no subtype</b> are skipped"], CODE["s-grid-code"],
    "Images with no known subtype are skipped so a correct answer is never marked wrong.")

slide("s-limits", head(8, "What these results do not show") + pts([
    "Warning|<b>No patient IDs</b>: one patient may be in train and test",
    "Warning|<b>Filename labels</b>: subtypes not verified by doctors",
    "Globe|<b>One source</b>: untested on other hospitals",
    "Search|<b>Whole image only</b>: no tumor location",
    "Chart|<b>Softmax ≠ probability</b> of disease",
    "Settings|<b>No full search</b> over hyperparameters"], "big"),
      "Being honest about the limits: these are classroom results on one public dataset.", "", part=8)

slide("s-end", f"""<div class="cover">
<div class="cover-l">
<p class="eyebrow"><x-icon name="Activity"></x-icon>Conclusion</p>
<h1 class="h1s">One shared CNN beat four separate CNNs on every task</h1>
{pts(["CheckCircle|Shared macro-F1: <b>1.00 / 0.98 / 0.97 / 0.91</b>",
      "Lightbulb|Next: <b>patient-level split</b>, verified labels, external data"], "big")}
<div class="nb"><x-icon name="Link"></x-icon><p><a href="https://colab.research.google.com/drive/19fjVE_O_9eXe8ZCsLZDQGCG9AbI1VvfC">Open the notebook on Google Colab</a></p></div>
</div>
<div class="cover-r cover-img"><img src="/_blob/345e8df7cf6d9f06f4ce5a5facf1e644" alt="Wireframe brain artwork"><div class="qa qpill"><p>Questions?</p></div><p class="credit">Artwork: Google DeepMind · Unsplash</p></div>
</div>""", "Mostafa closes and opens questions.", "cover-slide", footer=False)

deck = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-13T20:13:30Z"}, "lists": "css",
        "format": {"v": 1, "shared": ["project/deck.css"]},
        "title": "Brain scan classification with CNNs — Group 11",
        "order": SLIDES, "cover": "cover",
        "sections": {
            "s0": {"description": "Project, team and the four-task cascade.", "start": "cover"},
            "s1": {"description": "Part 1 · Khaled: data, setup and labels.", "start": "k-data"},
            "s2": {"description": "Part 2 · Omar: preprocessing, split and evaluation.", "start": "o-pre"},
            "s3": {"description": "Part 3 · Ahmed Faraj: convolution, modality model, training run.", "start": "f-conv"},
            "s4": {"description": "Part 4 · Ahmed Abdallah: CT tumor model.", "start": "a-model"},
            "s5": {"description": "Part 5 · Ahmed Essam: MRI tumor model.", "start": "e-model"},
            "s6": {"description": "Part 6 · Bassem: MRI subtype model and GroupNorm fix.", "start": "b-model"},
            "s7": {"description": "Part 7 · Mohamed Adel: shared multi-task model.", "start": "m-model"},
            "s8": {"description": "Part 8 · Mostafa: comparison, cascade, limits, conclusion.", "start": "s-compare"},
        },
        "faces": {
            "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"},
            "jetbrains-mono": {"family": "JetBrains Mono", "href": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&display=swap"},
            "noto-sans-arabic": {"family": "Noto Sans Arabic", "href": "https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@400;600&display=swap"},
        },
        "designSystems": []}
(ROOT / "project" / "deck.json").write_text(json.dumps(deck, ensure_ascii=False, indent=1))
print(len(SLIDES), "slides")
