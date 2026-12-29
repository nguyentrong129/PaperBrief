"""Build the single GPU notebook. All private inputs live outside the notebook."""

import ast
from pathlib import Path

import nbformat as nb

book = nb.v4.new_notebook(
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "kaggle": {
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
    }
)


def md(text):
    book.cells.append(nb.v4.new_markdown_cell(text))


def code(s):
    s = s.strip()
    if not s.startswith("%"):
        ast.parse(s)
    book.cells.append(nb.v4.new_code_cell(s))


src = (
    Path("src/paperbrief/train.py")
    .read_text(encoding="utf8")
    .replace("512, 192", "512, 576")
    .replace("4, 2, 4, 42", "3, 2, 4, 42")
    .replace("paperbrief-v1", "paperbrief-v2")
    .replace("vit5-lora-v1", "vit5-lora-v2")
    .replace("lora8-v1", "lora8-v2-qv-alpha16-drop05-lr2e-4")
    .replace("Drive checkpoint", "Kaggle checkpoint")
    .replace("step % 10", "step % 5")
    .replace(
        'if any(root.glob("step-*.pt")):',
        'if any(root.glob("step-*")) or (root/"best.txt").exists():',
    )
    .replace("Inspect Drive", "Inspect Kaggle output")
    .replace(
        'p.with_suffix(".sha256").write_text(checksum)',
        'marker=p.with_suffix(".sha256")\n    marker.with_suffix(".pending").write_text(checksum)\n    marker.with_suffix(".pending").replace(marker)',
    )
    .replace("key = sha(data)", "key = str(sorted(HASHES.items())) + sha(data)")
    .replace("truncation=True", "truncation=False")
)
import json
import re
import subprocess
from textwrap import dedent, indent


def source(name):
    return Path(f"src/paperbrief/{name}.py").read_text(encoding="utf8")


def part(name, a, b):
    return (
        source(name).split(a, 1)[0]
        if not b
        else a + source(name).split(a, 1)[1].split(b, 1)[0]
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def section(number, title, explanation):
    md(f"## {number:02d} · {title}\n\n{explanation}")


def constant(name, value):
    code(f"{name} = {value!r}")


gpu = Path("models/v2/kaggle")
manifest = read(gpu / "verified.json")

history = read(gpu / "vit5-lora-v2/history.json")
logs = next(gpu.glob("*.log")).read_text(encoding="utf8")
samples = [
    (int(i), float(f))
    for i, f in re.findall(r"(\d+) / 177 loss ([\d.]+) seconds", logs)
]
assert samples and len(samples) == len(dict(samples))
md("""# PaperBrief · Tóm tắt bài báo khoa học tiếng Việt

**Một bài báo, ba cách chọn thông tin.** Theo dõi cùng một tài liệu từ văn bản gốc đến câu tóm tắt và các đoạn dùng để sinh câu.

| Muốn xem | Mục |
|---|---|
| Dữ liệu và Ridge | 04–07 |
| ViT5 và lịch sử train | 08–12 |
| BGE-M3 và FAISS | 13–16 |
| Đánh giá và thử tệp riêng | 17–20 |""")
section(
    1,
    "Bài toán và kiến trúc",
    """Ridge trích nguyên câu. ViT5 đọc đoạn đầu và cuối. RAG tìm hai đoạn theo nghĩa rồi đưa vào cùng ViT5. Cả hai nhánh sinh đều tóm tắt từng đoạn trước khi tổng hợp.

**Chạy mặc định** từ thư mục dự án hoặc notebooks, với môi trường .venv. Đọc adapter best-177, không train. Trên Kaggle gắn bộ pb2 riêng, thư mục vit5-lora-v2 từ output cũ và bản valid.json đầy đủ từ data/v2 làm Input riêng tư. Bật Internet để tải trọng số công khai. Không đưa nhãn test lên Kaggle. Giữ notebook riêng tư nếu lưu output có văn bản.""",
)
section(
    2,
    "Thư viện",
    "Máy cá nhân dùng requirements.txt. Trên Kaggle, chạy cell cài đặt trước khi import. Không gửi nội dung bài báo tới dịch vụ embedding.",
)
code("""
from pathlib import Path
KAGGLE = Path("/kaggle/input").is_dir()
if KAGGLE:
    import subprocess, sys
    deps = [
        "transformers==4.57.3", "peft==0.18.0", "accelerate==1.12.0",
        "sentencepiece", "faiss-cpu==1.12.0", "onnxruntime==1.23.2",
        "rapidfuzz", "pymupdf", "defusedxml", "matplotlib",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps],check=True)
""")
code(
    """
import io, re, zipfile, unicodedata, shutil
from collections import Counter
from functools import lru_cache
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from defusedxml.ElementTree import fromstring
from rapidfuzz.distance import LCSseq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from peft import PeftModel
"""
    + src[src.index("import gzip") : src.index("MODEL =")]
)
section(
    3,
    "Cấu hình và thiết bị",
    "CPU chạy được bản demo. GPU dùng khi có sẵn. Đổi DEMO_FILE thành đường dẫn PDF hoặc DOCX để thử thêm tệp ở mục 19.",
)
code(
    """
ROOT = Path("/kaggle/working") if KAGGLE else Path.cwd()
if not KAGGLE and ROOT.name=="notebooks":
    ROOT=ROOT.parent
INPUT = Path("/kaggle/input") if KAGGLE else ROOT/"data/v2/kaggle"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(min(3,torch.get_num_threads()))
DEMO_FILE = None if KAGGLE else ROOT/"results/samples/CTU-5339.pdf"
RESUME = False
print(DEVICE, ROOT)
"""
    + src[src.index("MODEL =") : src.index("def sha")]
)
section(
    4,
    "Đọc dữ liệu và khám phá",
    "Mỗi bản ghi huấn luyện có source do Ridge chọn và target là tóm tắt tác giả. Đo số từ theo khoảng trắng. Chỉ dùng tập train cho biểu đồ phân bố.",
)
constant("HASHES", read("results/details/input_hashes.json"))
code("""
def unique(root, name):
    paths=list(root.rglob(name))
    if len(paths)!=1:
        raise ValueError(f"Cần đúng một {name} trong {root}")
    return paths[0]

def rows(split):
    name=f"pb2-{split}.json"
    blob=unique(INPUT,name).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=HASHES[name]:
        raise ValueError(f"Sai phiên bản {name}")
    return json.loads(blob)

train_rows=rows("train")
valid_rows=rows("valid")
for key in ("source","target"):
    sizes=[len(row[key].split()) for row in train_rows]
    print(key,np.percentile(sizes,[0,50,100]))
    plt.hist(sizes,bins=20,alpha=.6,label=key)
plt.xlabel("Số từ")
plt.ylabel("Số bài")
plt.legend()
plt.show()
""")
section(
    5,
    "Đọc PDF, DOCX và làm sạch",
    """Bộ dữ liệu đã được làm sạch trước khi đóng gói. Hàm dưới đây đọc tệp mới giống web. Giữ số trang khi PDF có lớp chữ. Loại phần tóm tắt Việt, Anh và tài liệu tham khảo theo tiêu đề. Nếu ranh giới mơ hồ, dừng để tránh đưa đáp án vào nguồn. Chưa có OCR.""",
)
code(part("papers", "START =", "def extract("))
reader = part("demo", "def blocks_for", "def summarize")
code(reader.split("    raw =")[0] + "    return pages\n")
code("def body_blocks(pages):\n    raw =" + reader.split("    raw =")[1])
section(
    6,
    "Khóa các tập dữ liệu",
    "472 bài train, 59 validation, 59 test. Chỉ xác minh mã và cấu trúc của test. Chọn ví dụ từ validation theo thứ tự đã lưu, trước khi xem điểm.",
)
code("""
test_inputs=rows("test")
groups=[train_rows,valid_rows,test_inputs]
assert list(map(len,groups))==[472,59,59]
assert len({r["id"] for group in groups for r in group})==590
assert all("target" not in r for r in test_inputs)
del groups,test_inputs
valid_path=unique(INPUT,"valid.json") if KAGGLE else ROOT/"data/v2/valid.json"
validation=json.loads(valid_path.read_text(encoding="utf8"))
targets={r["id"]:r["target"] for r in valid_rows}
assert len(validation)==len({r["id"] for r in validation})==59
assert all(targets[r["id"]]==r["target"] for r in validation)
example=validation[0]
body=example["body"]
print(example["id"],len(body),"ký tự")
""")
section(
    7,
    "Baseline Ridge",
    "Mỗi câu nhận một điểm từ vị trí, tần suất từ và dấu hiệu nội dung. Giữ tối đa 5 câu theo thứ tự gốc. Khi chuẩn bị dữ liệu train, bundle.py còn loại câu cuối nếu source vượt 512 token.",
)
code(
    part("core", "def words", "def rouge")
    + part("core", "def sentences", "def features")
)
features = part("core", "def features", "def extractive")
code(features)
code("""RIDGE = json.loads(
    (unique(INPUT, "ranker.json") if KAGGLE else ROOT / "models/v2/ranker.json")
    .read_text(encoding="utf8")
)""")
code(
    part("core", "def extractive", "def train_ranker")
    + """
def ridge(text):
    matches=extractive(text,RIDGE["weights"],RIDGE["count"])
    return " ".join(m[0] for m in matches)

ridge_text=ridge(body)
print(ridge_text)
"""
)
section(
    8,
    "Tokenization và chia đoạn",
    "Encoder của ViT5 nhận tối đa 512 token khi train, decoder tối đa 576. Lúc suy luận, chia thân bài thành các đoạn tối đa 448 token, chồng lấn khoảng 48 token. Lưu vị trí ký tự để đối chiếu.",
)
code("""
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=not KAGGLE)
for field,limit in [("source",MAX_IN),("target",MAX_OUT)]:
    lengths=[len(tok.encode(r[field])) for r in train_rows+valid_rows]
    print(field,max(lengths),"/",limit)
    assert max(lengths)<=limit
""")
code(part("search", "def split_chunks", "def vec("))
code("""
def make_chunks(text):
    chunks=list(split_chunks(text,tok.backend_tokenizer))
    for i,c in enumerate(chunks,1):
        c["id"]=i
        assert text[c["start"]:c["end"]]==c["text"]
    return chunks

chunks=make_chunks(body)
print(len(chunks),"đoạn")
print(chunks[0]["tokens"],chunks[0]["text"][:160])
""")
section(
    9,
    "ViT5 và LoRA",
    "Dùng lại adapter best-177. LoRA cập nhật các lớp q và v với rank 8, alpha 16 và dropout 0,05. Kiểm tra tệp trước khi nạp.",
)
constant(
    "ADAPTER_HASHES", {Path(k).name: v for k, v in manifest.items() if "best-177/" in k}
)
code("""
run=unique(INPUT,"vit5-lora-v2") if KAGGLE else ROOT/"models/v2/kaggle/vit5-lora-v2"
adapter=run/"best-177"
def verify_adapter():
    for name,digest in ADAPTER_HASHES.items():
        assert hashlib.sha256((adapter/name).read_bytes()).hexdigest()==digest,name
if not RESUME:
    verify_adapter()
print(adapter.name)
""")
section(
    10,
    "Huấn luyện và khôi phục checkpoint",
    """Mặc định bỏ qua mọi thao tác huấn luyện. Các cell dưới minh họa quy trình V2. Chỉ bật RESUME trên Kaggle khi có checkpoint đáng tin cậy. Working lưu bản sao riêng, không ghi vào adapter gốc. Checkpoint đầy đủ dừng ngay. Bước 1, mỗi 5 bước và cuối epoch lưu trọng số, optimizer, scheduler và trạng thái ngẫu nhiên. Muốn tiếp tục ở phiên khác, cần gắn output đã lưu.""",
)
code(src[src.index("def sha") : src.index("def restore")])
code(src[src.index("def restore") : src.index("def train")])
code("""
if RESUME:
    assert KAGGLE and DEVICE=="cuda"
    resume_root=ROOT/"resume-only"
    resume_root.mkdir(exist_ok=True)
    resume_dir=resume_root/"vit5-lora-v2"
    if not resume_dir.exists():
        shutil.copytree(run,resume_dir)
    payload="".join(
        json.dumps(dict(r,split=split),ensure_ascii=False)+"\\n"
        for split,data_rows in [("train",train_rows),("valid",valid_rows)]
        for r in data_rows
    )
    data=resume_root/"paperbrief-v2.jsonl.gz"
    data.write_bytes(gzip.compress(payload.encode(),mtime=0))
""")
train = dedent(src.split("def train(root):")[1])


def block(a, b=None):
    start = train.index(a)
    return train[start : train.index(b, start) if b else None].strip()


code(
    "continue_run=False\nif RESUME:\n"
    + indent(
        block("key =", "if state and").replace("run = root", "run = resume_root"),
        "    ",
    )
    + """
    if not state:
        raise RuntimeError("Không có checkpoint. Dừng để tránh train từ đầu.")
    continue_run=not state.get("done",False)
    print("Bước",state["step"],"cần tiếp tục",continue_run)
"""
)
for title, a, b in [
    ("Khởi tạo các lớp LoRA", "torch.manual_seed", "collate ="),
    ("Mã hóa các cặp huấn luyện", "collate =", "opt ="),
    ("Khôi phục optimizer và trạng thái ngẫu nhiên", "opt =", "def batch"),
    ("Đóng gói một checkpoint", "def batch", "start = time"),
    ("Cập nhật trọng số và xác thực cuối epoch", "start = time", None),
]:
    md("### " + title)
    code("if continue_run:\n" + indent(block(a, b), "    "))
section(
    11,
    "Training loss và validation loss",
    "Các chấm training là loss của nhóm cập nhật được ghi trong log Kaggle, không phải trung bình epoch. Validation được đo cuối mỗi epoch. Loss thấp nhất ở bước 177. Đây là lịch sử gốc, không tự thay khi chạy ví dụ.",
)
constant("training_points", samples)
constant("history", history)
code("""
steps,losses=zip(*training_points)
fig,ax=plt.subplots(figsize=(9,3.5))
ax.plot(steps,losses,".-",label="Train · nhóm cập nhật",color="#126c88")
ax.plot([r["step"] for r in history],[r["validation_loss"] for r in history],
        "o-",label="Validation · cuối epoch",color="#cc582a")
ax.set(xlabel="Bước tối ưu",ylabel="Loss",title="ViT5 LoRA · bản huấn luyện V2")
ax.legend()
plt.tight_layout()
plt.show()
""")
section(
    12,
    "Suy luận với ViT5",
    "Nạp adapter vào bộ nhớ, giữ nguyên tệp. Mỗi đoạn sinh tối đa 112 token. Bản tổng hợp có tối đa 288 token. Báo khi không gặp EOS.",
)
code("""
if RESUME:
    adapter=run/(run/"best.txt").read_text().strip()
    print("Adapter từ phiên khôi phục",adapter.name)
base=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REV,local_files_only=not KAGGLE)
model=PeftModel.from_pretrained(base,adapter,local_files_only=True).merge_and_unload()
model=model.to(DEVICE).eval()
model.config.use_cache=True
""")
code(
    part("inference", "def generate", "def infer").replace(
        "truncation=False)", "truncation=False).to(DEVICE)"
    )
)
code("""
def summarize_chunks(selected):
    parts,ok=generate(tok,model,[c["text"] for c in selected],112)
    final,done=generate(tok,model,[" ".join(parts)],288)
    if not (ok and done):
        print("Chạm giới hạn sinh, cần kiểm tra phần cuối.")
    return final[0].strip()

def boundary(chunks):
    return [chunks[0],chunks[-1]] if len(chunks)>1 else chunks

vit5_text=summarize_chunks(boundary(chunks))
print(vit5_text)
""")
section(
    13,
    "Embedding ngữ nghĩa với BGE-M3",
    "Dùng bản ONNX 8-bit trên CPU. Mỗi đoạn lấy vector ở token đầu, chuẩn hóa L2. Chỉ tải model công khai khi thiếu cache. Nội dung được xử lý tại máy đang chạy notebook.",
)
code(part("semantic", "ENCODER =", "def assets"))
code(part("semantic", "def assets", "@lru_cache"))
code(part("semantic", "@lru_cache", "def embed"))
code(part("semantic", "def embed", "def build_index"))
code("""
if KAGGLE:
    assets(offline=False)
query_vector=embed([QUERY])
vectors=embed([c["text"] for c in chunks])
print(vectors.shape, np.linalg.norm(vectors[0]))
""")
md("""### Thử chia đoạn theo chủ đề

Theo [video về semantic chunking](https://youtu.be/91FggGNBED0?t=810), so độ tương đồng giữa các câu liền kề. Ví dụ nhỏ này cắt tại các điểm có độ tương đồng thấp hơn phân vị 20 của chính mẫu. Đây là ngưỡng minh họa. Mỗi nhóm vẫn phải qua bộ chia 448 token trước khi vào ViT5. Phép đo chính giữ nguyên đoạn gốc.""")
code(r"""
def topic_groups(text):
    starts=[0]+[m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=\S)",text)]
    edges=starts+[len(text)]
    sentences=[text[a:b] for a,b in zip(starts,edges[1:])]
    if len(sentences)<2:
        return [text]
    x=embed(sentences)
    cosine=(x[:-1]*x[1:]).sum(axis=1)
    threshold=np.quantile(cosine,0.20)
    cuts=[0]+[i for i,v in zip(starts[1:],cosine) if v<threshold]+[len(text)]
    return [text[a:b] for a,b in zip(cuts,cuts[1:])]

sample=chunks[0]["text"]
topics=topic_groups(sample)
assert "".join(topics)==sample
for group in topics:
    print(len(make_chunks(group)),"đoạn ViT5",group[:85])
""")
section(
    14,
    "Chỉ mục FAISS",
    "Mỗi bài có chỉ mục riêng trong RAM. Tích vô hướng giữa hai vector đơn vị bằng cosine. Không truy xuất từ bài khác.",
)
code(
    part("semantic", "def build_index", "def rank_chunks")
    + "\nindex=build_index(vectors)\nprint(index.ntotal,index.d)"
)
section(
    15,
    "Chọn hai đoạn liên quan",
    "Xếp hạng theo độ tương đồng với truy vấn cố định. Điểm là mức gần nhau trong không gian vector, không phải xác suất phát biểu đúng.",
)
code(
    part("semantic", "def rank_chunks", "def semantic_search")
    + """
hits=rank_chunks(chunks,index,query_vector)
print(QUERY)
for hit in hits:
    print(hit["id"],round(hit["score"],4),hit["start"],hit["end"],hit["text"][:100])
"""
)
section(
    16,
    "RAG kết hợp ViT5",
    "Sắp xếp hai đoạn được chọn theo vị trí xuất hiện trong bài rồi dùng cùng hàm sinh với mục 12. Bài chỉ có một hoặc hai đoạn sẽ dùng chung nguồn.",
)
code(
    part("semantic", "def semantic_search", "if __name__")
    + """
rag_text=summarize_chunks(sorted(hits,key=lambda h:h["start"]))
print(rag_text)
"""
)
section(
    17,
    "Đánh giá ROUGE",
    "Tính F1 trên unigram, bigram và dãy con chung dài nhất. Chuẩn hóa Unicode NFC và chữ thường như bộ chấm cũ. Ví dụ dưới chỉ tính cho một bài validation.",
)
code(part("core", "def rouge", "def prepare"))
code("""
def report(predictions,target):
    print(f"{'Phương pháp':20} {'R-1':>7} {'R-2':>7} {'R-L':>7}")
    for method,pred in predictions.items():
        scores=np.array(rouge(pred,target))*100
        print(f"{method:20}",*(f"{v:7.2f}" for v in scores))

predictions={"Ridge":ridge_text,"ViT5":vit5_text,"BGE-M3 + ViT5":rag_text}
report(predictions,example["target"])
""")
section(
    18,
    "So sánh ba phương pháp",
    "Đọc song song nội dung và độ dài. Ridge có ngân sách riêng. Hai nhánh sinh dùng cùng checkpoint và ngân sách. Điểm trên một bài không đại diện cho cả tập.",
)
code("""
for label,prediction in predictions.items():
    print(label,len(prediction.split()),"từ")
    print(prediction,"\\n")
print("Tham chiếu validation",example["target"])
""")


def table(values):
    return (
        "| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L |\n|---|---:|---:|---:|\n"
        + "\n".join(
            f"| {label} | {a:.2f} | {b:.2f} | {c:.2f} |"
            for label, (a, b, c) in values.items()
        )
    )


metrics = read("results/metrics.json")["methods"]
md(
    "### Kết quả lịch sử · 59 bài test đã khóa\n\n"
    + table(
        {
            label: metrics[key]["mean"]
            for key, label in [
                ("ridge", "Ridge"),
                ("vit5", "ViT5"),
                ("rag", "RAG từ vựng V2"),
            ]
        }
    )
    + "\n\nĐây là điểm từ results/metrics.json. BGE-M3 chưa được chấm trên test."
)
bench = Path("results/details/semantic-validation.json")
if bench.exists():
    rows = read(bench)["rows"]
    if len(rows) == 3:
        md(
            "### Kiểm tra nhanh · 3 bài validation đầu tiên\n\n"
            + table(
                {
                    label: [sum(r[key][i] for r in rows) * 100 / 3 for i in range(3)]
                    for key, label in [
                        ("ridge", "Ridge"),
                        ("vit5", "ViT5"),
                        ("legacy", "RAG từ vựng V2"),
                        ("rag", "RAG BGE-M3"),
                    ]
                }
            )
            + "\n\nĐiểm trung bình trên cùng ba bài. Không so trực tiếp với bảng test hoặc dùng làm điểm CV."
        )
md("""### Chạy lại phép đo trên validation

Đặt N_VALID bằng 3 để lặp lại mẫu hoặc 59 để đo toàn bộ validation. Mặc định 0 để tránh chạy dài trên CPU. Tái tạo cách đếm từ băm của V2 ngay bên dưới để so sánh với BGE-M3. Không đọc nhãn test và không ghi đè bảng điểm.""")
code("import zlib\nDIM=1024\n" + part("search", "def vec(", "def index_for"))
code("""
def compare_one(row):
    text=row["body"]
    pieces=make_chunks(text)
    old_index=build_index(np.stack([vec(c["text"]) for c in pieces]))
    old_hits=rank_chunks(pieces,old_index,vec(QUERY)[None,:])
    selections={
        "ViT5":boundary(pieces),
        "RAG V2":sorted(old_hits,key=lambda h:h["start"]),
        "RAG BGE-M3":semantic_search(pieces),
    }
    outputs={"Ridge":ridge(text)}
    for name,selected in selections.items():
        outputs[name]=summarize_chunks(selected)
    return {label:rouge(pred,row["target"]) for label,pred in outputs.items()}
""")
code("""
N_VALID=0
assert 0<=N_VALID<=len(validation)
if N_VALID:
    scores=[]
    for i,row in enumerate(validation[:N_VALID],1):
        scores.append(compare_one(row))
        print(i,"/",N_VALID)
    for label in scores[0]:
        mean=np.mean([s[label] for s in scores],axis=0)*100
        print(label,mean.round(2))
""")
section(
    19,
    "Demo trên PDF hoặc DOCX",
    "Mặc định dùng [bài báo mẫu của Đại học Cần Thơ](https://ctujsvn.ctu.edu.vn/index.php/ctujsvn/article/view/5339) nếu có trên máy. Không tự tải tài liệu. Đoạn tham khảo cần được kiểm tra thủ công.",
)
code("""
def demo(path):
    pages=blocks_for(path.read_bytes(),path.name)
    text=" ".join(b["text"] for b in body_blocks(pages))
    pieces=make_chunks(text)
    selected=semantic_search(pieces)
    print("Ridge",ridge(text))
    print("ViT5",summarize_chunks(boundary(pieces)))
    print("BGE-M3 + ViT5",summarize_chunks(selected))
    for hit in selected:
        print(hit["id"],hit["start"],hit["end"],hit["text"][:180])

if DEMO_FILE and Path(DEMO_FILE).is_file():
    demo(Path(DEMO_FILE))
else:
    print("Đặt DEMO_FILE ở mục 03 để thử tệp riêng.")
""")
section(
    20,
    "Kết luận và giới hạn",
    """Ridge có ROUGE cao nhất trong ba phương pháp trên bảng test lịch sử. Bản RAG từ vựng kém ViT5 trên cả ba chỉ số. BGE-M3 thay đổi cách tìm đoạn, vẫn có thể bỏ sót kết quả quan trọng khi chỉ chọn hai đoạn.

ROUGE đo mức trùng văn bản. Muốn kiểm tra độ chính xác cần đọc từng phát biểu cùng đoạn gốc. Chỉ tính Recall@k và MRR khi đã có nhãn đoạn liên quan. Chọn cấu hình trên validation trước khi đánh giá test.

**Tham khảo** · [Quy trình RAG](https://youtu.be/_F7Gnmk5Ta4) · [Chia đoạn theo ngữ nghĩa](https://youtu.be/91FggGNBED0) · [BGE-M3 ONNX](https://huggingface.co/Xenova/bge-m3)""",
)

# Format all cells in one pass without executing them.
import sys

raw = nb.writes(book)
formatted = subprocess.run(
    [
        sys.executable,
        "-m",
        "ruff",
        "format",
        "--no-cache",
        "--stdin-filename",
        "PaperBrief.ipynb",
        "-",
    ],
    input=raw.encode(),
    stdout=subprocess.PIPE,
    check=True,
).stdout.decode()
book = nb.reads(formatted, as_version=4)
for i, cell in enumerate(book.cells):
    cell.id = f"pb-{i:03d}"
    if cell.source.startswith(
        (
            "HASHES =",
            "RIDGE =",
            "ADAPTER_HASHES =",
            "training_points =",
            "if RESUME:",
            "continue_run =",
            "if continue_run:",
            "def features(",
            "def restore(",
            "def sha(",
        )
    ):
        cell.metadata["jupyter"] = {"source_hidden": True}
    if cell.cell_type == "code":
        ast.parse(cell.source)
nb.validate(book)
target = Path("notebooks/PaperBrief.ipynb")
nb.write(book, target)
print(len(book.cells))
