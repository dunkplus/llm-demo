"""
Phase 1.5: 基于真实法条构造 SFT 微调数据集
来源：data/raw/ 下 351 条法条 + data/cases/ 下 20 个案例
输出：datasets/train.jsonl, val.jsonl, test.jsonl (7:1.5:1.5)
"""
import json, os, re, random
random.seed(42)

RAW_DIR = 'D:/llm-demo/data/raw'
CASE_DIR = 'D:/llm-demo/data/cases'
OUT_DIR = 'D:/llm-demo/datasets'

SYSTEM_PROMPT = (
    "你是一位劳动法专家，精通《中华人民共和国劳动合同法》《中华人民共和国劳动法》"
    "及相关司法解释。请基于法条原文回答问题，必须引用具体法条编号。"
    "如果问题超出劳动法范围或无法从法条中找到依据，请明确告知无法回答。"
)

# ── 场景分类 ──
CONTRACT_KEYWORDS = ['试用期', '签订', '订立', '劳动合同期限', '书面合同', '无固定期限',
                     '合同期满', '续订', '变更', '履行']
DISMISS_KEYWORDS = ['解除', '终止', '辞退', '辞职', '裁员', '开除', '除名',
                    '经济性裁员', '提前三十日', '预告']
COMPENSATION_KEYWORDS = ['经济补偿', '赔偿', '补偿金', '双倍工资', '工资',
                         '加班', '加班费', '劳动报酬', '拖欠', '扣工资',
                         '年休假', '病假', '产假', '医疗期', '工伤']
COMPETE_KEYWORDS = ['竞业限制', '竞业禁止', '商业秘密', '保密', '知识产权']

refusal_questions = [
    ("社保怎么交？", "社会保险"),
    ("工伤认定需要什么材料？", "工伤保险"),
    ("个人所得税怎么算？", "个人所得税"),
    ("离婚财产怎么分割？", "婚姻法"),
    ("房产过户需要什么手续？", "房产法"),
    ("公司不给我交公积金怎么办？", "住房公积金"),
    ("被诈骗了怎么报警？", "刑法"),
    ("商标怎么注册？", "知识产权法"),
    ("医疗事故怎么鉴定？", "医疗法"),
    ("继承遗产需要交税吗？", "继承法"),
    ("交通事故责任怎么划分？", "交通法"),
    ("公司能不能查我的犯罪记录？", "个人信息保护法"),
    ("外国人工作签证怎么办？", "出入境管理法"),
    ("排污许可怎么申请？", "环保法"),
    ("食品安全问题怎么投诉？", "食品安全法"),
    ("公司上市需要什么条件？", "证券法"),
    ("非全日制用工能享受带薪年假吗？", "超范围"),
    ("怎么申请低保？", "社会救助"),
    ("失业保险金怎么领？", "失业保险"),
    ("公司注销后债务谁承担？", "公司法"),
    ("员工借了公司的钱不还怎么办？", "民事借贷"),
    ("公司董事会决议违法怎么办？", "公司法"),
    ("企业年金怎么提取？", "养老保险"),
    ("特许经营权怎么转让？", "商法"),
    ("公司可以搜查员工私人物品吗？", "隐私权"),
    ("员工自杀公司要负责吗？", "侵权法"),
    ("职业病诊断找哪个机构？", "职业病防治法"),
    ("怀孕期间被辞退能恢复劳动关系吗？", "超范围（不属于本系统）"),
    ("怎么查公司有没有偷税漏税？", "税法"),
    ("公司能不能强制要求员工转发朋友圈？", "超范围"),
    ("电子合同有没有法律效力？", "电子商务法"),
    ("合伙企业的债务怎么承担？", "合伙企业法"),
    ("公司能不能因为员工朋友圈言论开除？", "超范围（涉及宪法言论自由）"),
    ("怎么申请行政复议？", "行政法"),
    ("公司能不能查员工的银行流水？", "个人信息保护"),
    ("劳务派遣工能和正式工同工同酬吗？", "超范围"),
    ("怎么举报公司非法集资？", "金融法"),
    ("员工可以拒绝出差吗？", "劳动合同履行"),
    ("公司搬迁到外省，员工不去能拿补偿吗？", "超范围"),
    ("试用期被证明不符合录用条件怎么认定？", "劳动合同解除"),
    ("企业年金和社保有什么区别？", "养老保险"),
    ("公司可以单方面取消年终奖吗？", "劳动报酬"),
    ("员工在竞争对手那兼职合法吗？", "竞业限制"),
    ("公司可以和员工约定违约金吗？", "劳动合同法"),
    ("劳动合同到期不续签有补偿吗？", "经济补偿"),
    ("哺乳期女职工有什么特殊保护？", "女职工保护"),
    ("公司可以要求员工垫付费用吗？", "劳动报酬"),
    ("员工被行政拘留了，公司能开除吗？", "超范围"),
    ("公司被收购了，原劳动合同还有效吗？", "劳动合同变更"),
    ("员工参加工会活动被扣工资合法吗？", "劳动法"),
]

# ── 加载法条 ──
def load_articles():
    articles = []
    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.endswith('.jsonl'):
            continue
        source = fname.replace('.jsonl', '')
        with open(os.path.join(RAW_DIR, fname), 'r', encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                articles.append({
                    'article': obj.get('article', ''),
                    'content': obj.get('content', ''),
                    'source': source,
                })
    return articles

# ── 按场景分类法条 ──
def classify_article(art):
    text = art['article'] + art['content']
    if any(kw in text for kw in COMPENSATION_KEYWORDS):
        return '补偿'
    if any(kw in text for kw in DISMISS_KEYWORDS):
        return '解除'
    if any(kw in text for kw in COMPETE_KEYWORDS):
        return '竞业'
    if any(kw in text for kw in CONTRACT_KEYWORDS):
        return '签订'
    return '其他'

# ── 生成问答模板 ──
def generate_qa(art):
    """基于一条法条，生成多个问答对"""
    art_num = art['article']
    content = art['content']
    source = art['source']
    qas = []

    # 提取法条关键内容摘要（取前150字做简洁引用）
    summary = content[:150] + ('...' if len(content) > 150 else '')

    # 模板1：直接询问法条内容
    qas.append((
        f'{art_num}规定了什么内容？',
        f'根据《{source}》{art_num}规定：{summary}\n\n【引用】{source} {art_num}'
    ))

    # 模板2：根据场景关键词构造问题
    scenario_q = build_scenario_question(art)
    if scenario_q:
        qas.append(scenario_q)

    return qas

def build_scenario_question(art):
    """根据法条关键词构造场景化问题"""
    text = art['article'] + ' ' + art['content']
    art_num = art['article']
    content = art['content']
    source = art['source']

    templates = []

    if '试用期' in text:
        templates = [
            ('试用期最长可以约定多久？',
             f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'),
            ('公司可以和我约定两次试用期吗？',
             f'根据《{source}》{art_num}规定，同一用人单位与同一劳动者只能约定一次试用期。\n\n【引用】{source} {art_num}'),
        ]
        return templates[random.randint(0, len(templates)-1)]

    if '竞业限制' in text and '期限' in text:
        return (
            '竞业限制最长可以约定多久？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )
    if '竞业限制' in text and ('补偿' in text or '经济' in text):
        return (
            '竞业限制期间公司需要给补偿吗？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )
    if '竞业限制' in text:
        return (
            '竞业限制条款在什么情况下有效？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '经济补偿' in text or '经济赔偿' in text:
        return (
            f'什么情况下劳动者可以获得经济补偿？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '解除劳动合同' in text or '终止劳动合同' in text:
        return (
            '什么情况下可以解除劳动合同？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '无固定期限' in text:
        return (
            '什么情况下可以签订无固定期限劳动合同？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '书面' in text and '劳动合同' in text:
        return (
            '公司不签书面劳动合同会有什么后果？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '加班' in text or '延长工作时间' in text:
        return (
            '加班工资应该怎么算？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '拖欠' in text or '克扣' in text or '工资' in text and '支付' in text:
        return (
            '公司拖欠工资怎么办？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '裁减人员' in text or '裁员' in text:
        return (
            '公司裁员需要什么条件和程序？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '辞退' in text or '开除' in text:
        return (
            '公司违法辞退员工要承担什么责任？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '合同期限' in text or '固定期限' in text:
        return (
            '劳动合同的期限有哪几种？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '三十日' in text and '通知' in text:
        return (
            '劳动者辞职需要提前多久通知公司？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '报酬' in text or '工资' in text:
        return (
            '劳动者的工资应该如何支付？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '劳务派遣' in text:
        return (
            '劳务派遣中的劳动关系如何认定？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    if '社会保险' in text:
        return (
            '公司未给员工缴纳社保要承担什么责任？',
            f'根据《{source}》{art_num}规定：{content[:200]}\n\n【引用】{source} {art_num}'
        )

    # 默认：直接问法条内容
    return None

# ── 主流程 ──
def main():
    print('加载法条...')
    articles = load_articles()
    print(f'  法条总数: {len(articles)}')

    # 分类统计
    categories = {'签订': [], '解除': [], '补偿': [], '竞业': [], '其他': []}
    for art in articles:
        cat = classify_article(art)
        categories[cat].append(art)

    for cat, arts in categories.items():
        print(f'  {cat}: {len(arts)} 条')

    # 生成 QA 对
    print('\n生成 QA 对...')
    samples = []

    # 1. 基于法条生成
    for art in articles:
        qas = generate_qa(art)
        for q, a in qas:
            samples.append({
                'instruction': SYSTEM_PROMPT,
                'input': q,
                'output': a,
                'scenario': classify_article(art),
            })

    # 2. 拒答样本
    print(f'  生成拒答样本...')
    for q, reason in refusal_questions:
        samples.append({
            'instruction': SYSTEM_PROMPT,
            'input': q,
            'output': (
                f'抱歉，这个问题涉及{reason}，超出了我的知识范围。'
                f'我是基于《劳动合同法》《劳动法》及相关司法解释回答问题的劳动法助手，'
                f'无法就此问题提供法律意见。建议您咨询相关领域的专业律师。'
            ),
            'scenario': '拒答',
        })

    print(f'  总 QA 对: {len(samples)}')

    # 统计各场景
    scenario_counts = {}
    for s in samples:
        sc = s['scenario']
        scenario_counts[sc] = scenario_counts.get(sc, 0) + 1
    for sc, cnt in sorted(scenario_counts.items()):
        print(f'    {sc}: {cnt}')

    # 切分 train/val/test (7:1.5:1.5)
    random.shuffle(samples)
    n = len(samples)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    splits = {
        'train': samples[:train_end],
        'val': samples[train_end:val_end],
        'test': samples[val_end:],
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    for split_name, split_data in splits.items():
        path = os.path.join(OUT_DIR, f'{split_name}.jsonl')
        with open(path, 'w', encoding='utf-8') as f:
            for item in split_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f'\n  {split_name}: {len(split_data)} 条 → {path}')

    print(f'\n=== SFT 数据集构建完成 ===')

if __name__ == '__main__':
    main()
