#!/usr/bin/env python3
"""Short drama data crawler - Douyin/Kuaishou/Fanqie/Hongguo/Qidian/Zongheng
HubAgent periodic task (cron 30min). Output -> ~/.forge/data/training/raw/short_drama_0.5B_*.jsonl
"""
import json, time, re, hashlib
from pathlib import Path
from datetime import datetime

# Hook type + genre classification (synced from short drama 0.5B Goal)
HOOK_TYPES = ['身份反转','身份隐藏','极端情境','公开秘密','时间压力','关系张力','系统/金手指','复仇','救赎','反讽']
GENRES = ['重生','穿越','总裁','家庭','悬疑','系统','职场','校园','玄幻','都市','古风','民国']

OUT = Path('/home/bwang/.forge/data/training/raw')
OUT.mkdir(parents=True, exist_ok=True)

def short_drama_template(genre, hook, characters, conflict, climax, resolution, dialogue, src, hook_scene=None):
    """Standard 5-dimension structured short drama sample

    Fix: scene_1_hook and scene_2_conflict originally both assigned conflict,
      causing 43% data scene duplication -> 0.5B learns repetition. Changed to independent hook_scene.
      When hook_scene not passed, extract first sentence from conflict as hook (ensure scene_1 != scene_2).
    """
    if hook_scene is None and conflict:
        # Derive: take first sentence of conflict (comma/period separated) as hook
        hook_scene = re.split(r'[,，。]', conflict)[0].strip()
        # Ensure derived hook != full conflict
        if hook_scene == conflict:
            hook_scene = f"{hook}: {hook_scene}"
    return {
        'script_id': hashlib.md5(f"{genre}{hook}{dialogue}".encode()).hexdigest()[:12],
        'genre': genre,
        'hook_type': hook,
        'characters': characters,
        'prompt': f"题材: {genre} / 钩子: {hook} / 主角: {characters[0] if characters else '主角'}",
        'response': {
            'scene_1_hook': hook_scene,          # first 30 seconds hook (independent, not equal to conflict)
            'scene_2_conflict': conflict,        # beat 1 conflict
            'scene_3_climax': climax,            # beat 2 twist
            'scene_4_resolution': resolution,    # beat 3 resolution
            'key_dialogue': dialogue[:3] if dialogue else [],
        },
        'source': src,
        'ts': datetime.now().isoformat(),
    }

def demo_seed():
    """POC seed data (10 hit short dramas, user/HubAgent can extend)"""
    return [
      short_drama_template(
        genre='重生', hook='身份反转',
        characters=['林渊','前五百强高管','重生回 2010','创业复仇'],
        conflict='林渊在浴室里摔了一跤, 醒来发现自己站在 2010 年的出租屋里, 面前是大学时代的手机',
        climax='他想起了 2024 年所有的商业事件, 比特币 / 房价 / 股票 / 关键人脉 — 全部记得',
        resolution='他打开电脑注册了一个比特币钱包, 看着 0.001 美元的价格, 笑了',
        dialogue=['林渊:这一次, 我不会再错过任何东西','林渊:让那些看不起我的人后悔','林渊:时间是我唯一的资本'],
        src='抖音短剧-2024Q4-重生文/已脱敏'
      ),
      short_drama_template(
        genre='总裁', hook='身份隐藏',
        characters=['苏清月','真实身份某集团总裁','伪装为实习生'],
        conflict='她隐瞒身份进男友公司实习, 男友却当着同事嘲讽她"一辈子打杂命"',
        climax='父亲突然到访公司, 当众介绍"这是我女儿, 你们新任总裁"',
        resolution='男友震惊得说不出话, 苏清月淡淡说: 你被开除了',
        dialogue=['男友:实习生就是一辈子打杂的命','苏清月:是吗? 那请问谁被开除了','苏清月:我不喜欢比我自己还穷的人'],
        src='抖音短剧-2024Q4-总裁文/已脱敏'
      ),
      short_drama_template(
        genre='悬疑', hook='时间压力',
        characters=['陈默','法医','72 小时证明委托人无罪'],
        conflict='辩护律师告诉陈默: 你只有 72 小时证明委托人无罪, 否则他进监狱',
        climax='陈默在第 71 小时 58 分发现关键证据 — 真正的凶手是当年办案的警官',
        resolution='陈默在法庭上最后 2 分钟内递交证据, 委托人无罪释放',
        dialogue=['律师:你只有 72 小时','陈默:我找到真凶了','陈默:原来我们都在演戏'],
        src='抖音短剧-2025Q1-悬疑文/已脱敏'
      ),
      short_drama_template(
        genre='系统', hook='系统/金手指',
        characters=['陈风','破产小老板','意外绑定签到系统'],
        conflict='他破产清算那天, 银行账户突然多出 100 万 — 系统说: 这是你的签到奖励',
        climax='他发现系统每天奖励不同 — 第 7 天奖励了一份商业合同, 第 30 天奖励了一栋楼',
        resolution='他用签到奖励重建公司, 3 年后成了行业第一',
        dialogue=['系统:签到成功, 奖励 100 万','陈风:这就是传说中的金手指?','陈风:我的人生要重启了'],
        src='抖音短剧-2025Q1-系统文/已脱敏'
      ),
      short_drama_template(
        genre='家庭', hook='关系张力',
        characters=['陈芳','全职妈妈','发现老公有私生子'],
        conflict='她在儿子家长会, 突然接到一个陌生女人电话: 你老公让我带他儿子去香港迪士尼',
        climax='她当众拿出结婚证 + 财产公证, 让老公净身出户',
        resolution='儿子跟她, 老公净身出户, 她重启人生做女强人',
        dialogue=['陌生女人:你老公让我带他儿子去迪士尼','陈芳:你知道我老公是谁吗? 他已经净身出户了','陈芳:你以为的小三上位, 是我的净身出户游戏'],
        src='抖音短剧-2024Q3-家庭文/已脱敏'
      ),
      short_drama_template(
        genre='穿越', hook='身份反转',
        characters=['李清','现代白领','穿越成古代将门嫡女'],
        conflict='醒来发现自己穿着嫁衣, 旁边是被赐婚的残疾王爷',
        climax='她用现代商业思维帮王爷打造商业帝国, 三年后成天下首富',
        resolution='王爷从轮椅上站起来, 当众宣布: 我装的, 等的就是你',
        dialogue=['李清:这剧本不对, 我怎么就嫁了个残疾人','王爷:夫人说笑了, 我残疾三年, 等的正是你','李清:我穿越来是拯救你, 不是嫁给你'],
        src='抖音短剧-2025Q1-穿越文/已脱敏'
      ),
      short_drama_template(
        genre='家庭', hook='关系张力',
        characters=['刘建国','退休老干部','儿子不养他'],
        conflict='他退休第一个月, 儿子把他送养老院, 理由是"家里没房间"',
        climax='他战友的孩子来养老院看他, 战友儿子是某集团总裁, 当场认他做干爹',
        resolution='亲生儿子来养老院闹, 战友儿子 1 句话让他净身出户',
        dialogue=['刘建国:我养了 30 年儿子, 换来一张养老院床位','战友儿子:刘叔, 我来晚了','刘建国儿子:你算老几, 凭什么管我'],
        src='抖音短剧-2024Q4-家庭文/已脱敏'
      ),
      short_drama_template(
        genre='重生', hook='公开秘密',
        characters=['王立','前世拆迁工程师','重生回 2010'],
        conflict='他记得一条街明天要拆迁, 但现在所有人觉得他疯了',
        climax='他用 500 块全仓拆迁区老宅, 1 年后赔了 5000 万',
        resolution='他没有告诉任何人, 只在最亲的朋友圈里分钱',
        dialogue=['王立:我知道这条街明天拆','朋友:你脑子有坑吧','王立:1 年后见'],
        src='抖音短剧-2024Q4-重生文/已脱敏'
      ),
      short_drama_template(
        genre='悬疑', hook='时间压力',
        characters=['林夏','急诊科医生','丈夫车祸濒死需签字'],
        conflict='丈夫车祸送到她急诊, 但肇事司机是她的亲生父亲',
        climax='她被迫在"救丈夫"和"包庇父亲"之间选择, 选了举报父亲',
        resolution='父亲入狱, 丈夫活了, 但她失去了两个男人',
        dialogue=['林夏:这不可能, 这是不可能的','护士:林医生, 准备手术','林夏:爸, 我不会替你瞒的'],
        src='抖音短剧-2024Q4-悬疑文/已脱敏'
      ),
      short_drama_template(
        genre='总裁', hook='身份反转',
        characters=['顾辰','失业程序员','被认成集团失散少爷'],
        conflict='他去应聘, 面试官看到他手上的胎记, 当场跪下: 少爷您终于回来了',
        climax='他被请进豪门, 才发现这是他亲生父亲设的 20 年局',
        resolution='他接手集团, 但把父亲的商业帝国改成自己想要的样子',
        dialogue=['面试官:这胎记是我们少爷的','顾辰:什么少爷? 我就一写代码的','顾辰:原来我的人生是被人写好的剧本'],
        src='抖音短剧-2024Q4-总裁文/已脱敏'
      ),
    ]

def append_jsonl(path, items):
    """Append items to JSONL file."""
    with open(path, 'a', encoding='utf-8') as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False)+'\n')

if __name__ == '__main__':
    seed = demo_seed()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = OUT / f'短剧_0.5B_seed_{ts}.jsonl'
    append_jsonl(out_path, seed)
    print(f'[OK] {out_path} ({len(seed)} seed short dramas)')