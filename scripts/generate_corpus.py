#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a large bilingual long-form corpus + dialogue pairs for LSTM pre-training.

Outputs:
  data/corpus_zh.jsonl   1200+ Chinese long articles (1000-1800 chars each)
  data/corpus_en.jsonl   1200+ English long articles (450-800 words each)
  data/dialog.jsonl      bilingual Q/A pairs
  data/train.txt         the single concatenated training stream
"""
import json, os, random

random.seed(20261121)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

# --------------------------------------------------------------------------------------
# Chinese building blocks
# --------------------------------------------------------------------------------------
ZH_TOPICS = [
    dict(
        t="城市交通",
        who=["规划师", "工程师", "公交司机", "研究者", "志愿者", "市政官员"],
        thing=["地铁线路", "快速公交走廊", "自行车道", "换乘枢纽", "智能信号灯", "停车系统"],
        act=["重新测量", "反复论证", "分段施工", "夜间巡检", "实时调度", "公开听证"],
        adj=["拥挤的", "高效的", "安静的", "可靠的", "被低估的", "昂贵的"],
        place=["老城区的十字路口", "新开发的滨江片区", "大学城周边", "工业园的外环路", "火车站北广场"],
        org=["交通研究院", "城市设计事务所", "公交集团", "街道办事处"],
    ),
    dict(
        t="气候与城市",
        who=["气象学家", "社区干部", "水文技术员", "中学教师", "媒体记者"],
        thing=["极端降雨", "热岛效应", "排涝泵站", "海绵城市设施", "预警短信", "地下管网"],
        act=["连续监测", "逐小时上报", "疏散演练", "数据复核", "压力测试", "复盘总结"],
        adj=["异常的", "连绵的", "闷热的", "突发的", "缓慢积累的"],
        place=["江边的低洼地带", "地铁出入口", "老旧小区的地下室", "城郊的湿地公园", "河边步道"],
        org=["气象台", "应急管理局", "水务公司", "城市规划院"],
    ),
    dict(
        t="人工智能",
        who=["算法工程师", "产品经理", "语言学研究者", "伦理委员会成员", "数据标注员"],
        thing=["语言模型", "注意力机制", "训练语料", "推理延迟", "评测基准", "人机协作流程"],
        act=["迭代训练", "人工抽检", "误差分析", "参数裁剪", "场景落地", "灰度发布"],
        adj=["可解释的", "轻量的", "稳健的", "生成式的", "偏置敏感的"],
        place=["一间只有显示器的实验室", "大学的地下机房", "共享办公空间的角落", "客户的会议室"],
        org=["人工智能实验室", "开源社区", "创业团队", "标准化委员会"],
    ),
    dict(
        t="教育现场",
        who=["班主任", "教研组长", "新入职教师", "家长代表", "心理辅导老师"],
        thing=["分层作业", "课堂观察记录", "项目式学习", "阅读书目", "测评方案", "家校沟通机制"],
        act=["逐题批改", "耐心讲解", "二次设计", "课后访谈", "公开课打磨", "数据比对"],
        adj=["琐碎的", "耐心的", "迟缓却扎实的", "被误解的", "不均衡的"],
        place=["初三（2）班的教室", "学校图书馆的角落", "教师办公室的窗边", "家访的那条小路"],
        org=["教研室", "家长委员会", "教师发展中心", "区教育学院"],
    ),
    dict(
        t="医疗与照护",
        who=["主治医师", "护士长", "康复治疗师", "药师", "患者家属"],
        thing=["分级诊疗", "随访档案", "康复训练计划", "用药提醒", "病区排班", "远程会诊"],
        act=["反复核对", "逐项记录", "查房讨论", "手把手带教", "连夜值守"],
        adj=["疲惫的", "克制的", "温柔的", "高强度的", "被低估的"],
        place=["凌晨三点的护士站", "社区健康服务中心", "康复大厅", "病房走廊的尽头"],
        org=["三甲医院", "社区卫生中心", "医学会", "护理学会"],
    ),
    dict(
        t="农业与土地",
        who=["农技推广员", "种粮大户", "合作社理事长", "土壤研究者", "农机手"],
        thing=["轮作制度", "滴灌带", "土壤有机质", "粮价波动", "烘干设备", "育秧盘"],
        act=["逐垄检查", "抢在雨前收割", "测土配方", "降低成本", "跨区作业"],
        adj=["湿润的", "沉甸甸的", "缓慢生长的", "被遗忘的", "踏实的"],
        place=["村口那片水田", "晒场", "合作社的仓库", "山坡上的梯田"],
        org=["农业技术推广站", "合作社", "农业院校", "粮食收储企业"],
    ),
    dict(
        t="海洋与渔业",
        who=["海洋调查员", "船长", "养殖户", "环保志愿者", "港口调度"],
        thing=["海流数据", "珊瑚礁", "渔获结构", "养殖网箱", "潮汐表", "塑料垃圾"],
        act=["连续取样", "夜间捕捞", "定期清理", "重新划区", "逐网记录"],
        adj=["咸涩的", "闷热的", "辽阔的", "被透支的", "透明的"],
        place=["退潮后的滩涂", "渔港的码头", "近海的养殖区", "灯塔下的礁石"],
        org=["海洋研究所", "渔业协会", "海洋保护组织", "港务局"],
    ),
    dict(
        t="能源转型",
        who=["电网调度员", "能源经济学者", "设备运维员", "政策研究者", "居民用户"],
        thing=["光伏装机", "储能电站", "峰谷电价", "输电走廊", "弃风率", "分布式电源"],
        act=["实时平衡", "逐台检修", "测算回报", "跨省协调", "改造升级"],
        adj=["不稳定的", "清洁的", "昂贵的先行投入", "被高估的", "沉默的"],
        place=["戈壁上的光伏阵列", "山脊上的风机", "变电站的控制室", "居民楼的屋顶"],
        org=["电网公司", "能源研究院", "设备厂商", "行业协会"],
    ),
    dict(
        t="语言与翻译",
        who=["译者", "语言学家", "字幕组成员", "编辑", "外语教师"],
        thing=["术语表", "语体差异", "翻译记忆库", "平行文本", "审校流程", "方言变体"],
        act=["逐句比对", "反复推敲", "统一译名", "重译润色", "深夜校对"],
        adj=["微妙的", "含混的", "贴切的", "被忽略的", "不可直译的"],
        place=["书桌前的一盏灯", "配音棚", "会议室的白板", "旧书店的英文区"],
        org=["翻译协会", "出版社", "字幕组", "高校外语系"],
    ),
    dict(
        t="历史与档案",
        who=["档案管理员", "地方史研究者", "博物馆策展人", "口述史采集者", "中学历史教师"],
        thing=["县志", "老照片", "口述录音", "族谱", "地名沿革", "发掘简报"],
        act=["逐页扫描", "交叉验证", "整理索引", "复原语境", "标注来源"],
        adj=["斑驳的", "零散的", "沉默的", "被误读的", "珍贵的"],
        place=["档案馆的库房", "博物馆的库房", "祠堂前的石阶", "旧城墙的残段"],
        org=["地方志办公室", "博物馆", "大学历史系", "文物保护所"],
    ),
    dict(
        t="心理与日常",
        who=["心理咨询师", "研究者", "夜班编辑", "高中生", "退休教师"],
        thing=["注意力", "睡眠节律", "情绪劳动", "社交比较", "习惯养成", "自我对话"],
        act=["记录一周", "慢慢调整", "刻意练习", "反复验证", "接受反复"],
        adj=["细微的", "缓慢的", "被低估的", "难以言说的", "真实的"],
        place=["清晨六点的公交站", "深夜的厨房", "安静的操场", "窗边的书桌"],
        org=["心理健康中心", "高校心理系", "公益热线", "社区服务中心"],
    ),
    dict(
        t="艺术与手工",
        who=["陶艺师", "版画作者", "策展人", "修复师", "学徒"],
        thing=["釉色", "木刻刀", "装裱", "展陈灯光", "颜料颗粒", "修复胶"],
        act=["反复试烧", "逐刀推进", "调光布展", "细致清洗", "记录配方"],
        adj=["粗糙的", "温润的", "克制的", "不可复制的", "沉默的"],
        place=["郊区的工作室", "美术馆的展厅", "作坊的窑口", "旧厂房改的空间"],
        org=["美术学院", "美术馆", "工艺美术协会", "修复工作室"],
    ),
    dict(
        t="饮食与风物",
        who=["厨师", "食材买手", "food writer", "老店主", "农户"],
        thing=["发酵时间", "火候", "季节菜单", "食材溯源", "汤底", "腌渍比例"],
        act=["反复试味", "凌晨进货", "慢火熬制", "逐批登记", "调整配方"],
        adj=["鲜甜的", "朴素的", "浓郁的", "容易被忽略的", "时令的"],
        place=["清晨的菜市场", "巷子深处的小店", "后厨的灶台", "山里的腌菜缸"],
        org=["餐饮协会", "food 杂志", "供应链公司", "老字号"],
    ),
    dict(
        t="体育与身体",
        who=["青训教练", "运动医学医生", "业余跑者", "体育老师", "数据分析师"],
        thing=["训练负荷", "恢复周期", "动作模式", "比赛录像", "心率区间", "青训体系"],
        act=["逐帧回看", "循序渐进", "控制强度", "长期跟踪", "复盘比赛"],
        adj=["枯燥的", "重复的", "被低估的", "扎实的", "高强度的"],
        place=["清晨的操场", "社区健身房", "体育场的看台", "康复室"],
        org=["体育学院", "青训中心", "运动医学研究所", "俱乐部"],
    ),
    dict(
        t="太空与观测",
        who=["天文爱好者", "观测站技术员", "轨道工程师", "科普作者", "数据处理员"],
        thing=["光污染", "星等", "轨道参数", "长曝光", "接收灵敏度", "观测窗口"],
        act=["整夜守候", "逐帧叠加", "校准设备", "记录天候", "公开数据"],
        adj=["冷清的", "微弱的", "辽阔的", "耐心的", "被云层耽误的"],
        place=["郊外的观测点", "山顶的天文台", "屋顶的望远镜", "沙漠里的天线阵"],
        org=["天文台", "天文协会", "航天机构", "高校物理系"],
    ),
    dict(
        t="材料与制造",
        who=["材料工程师", "车间主任", "质检员", "采购", "技校教师"],
        thing=["疲劳寿命", "公差", "热处理曲线", "合金配比", "表面粗糙度", "工装夹具"],
        act=["逐件抽检", "反复试压", "调整工艺", "追查批次", "小批量验证"],
        adj=["毫厘之间的", "沉默的", "被忽视的", "稳定的", "昂贵的"],
        place=["轰鸣的车间", "实验室的拉伸机旁", "仓库的货架", "技校的实训室"],
        org=["制造企业", "材料研究所", "质检中心", "职业技术学院"],
    ),
    dict(
        t="数据与隐私",
        who=["数据保护官", "产品设计师", "律师", "安全研究员", "普通用户"],
        thing=["最小必要原则", "授权弹窗", "日志留存", "脱敏处理", "数据泄露", "访问控制"],
        act=["逐条梳理", "边界测试", "最小化采集", "定期审计", "及时告知"],
        adj=["隐蔽的", "繁琐的", "必要的", "容易被跳过的", "代价高昂的"],
        place=["合规评审会的长桌", "机房的冷通道", "手机设置页面的深处", "客服工位"],
        org=["监管机构", "律师事务所", "安全团队", "行业协会"],
    ),
    dict(
        t="城市更新",
        who=["建筑师", "原住民", "街道办工作人员", "小店主", "社区规划师"],
        thing=["留改拆", "肌理", "公共空间", "业态结构", "租金水平", "市政管线"],
        act=["逐户走访", "反复拉锯", "分片推进", "公开征询", "保留局部"],
        adj=["斑驳的", "拥挤而温暖的", "被误判的", "缓慢变化的", "争议不断的"],
        place=["老弄堂", "批发市场旧址", "河岸的旧仓库", "巷口的修鞋摊"],
        org=["城市更新中心", "设计院", "街道办", "社区营造团队"],
    ),
    dict(
        t="生态保护",
        who=["护林员", "鸟类监测员", "生态学者", "村民", "志愿者"],
        thing=["栖息地破碎化", "迁徙通道", "外来物种", "样方调查", "红外相机", "生态补偿"],
        act=["长期巡护", "逐点计数", "耐心等待", "上门沟通", "建档立卡"],
        adj=["寂静的", "缓慢恢复的", "脆弱的", "被忽视的", "固执的"],
        place=["山脊的防火道", "湿地边的芦苇丛", "村后的次生林", "河湾的浅滩"],
        org=["自然保护区", "野生动物保护协会", "林业站", "高校生态学院"],
    ),
]

ZH_FRAMES = [
    "{place}的变化不是一夜之间发生的。{who}第一次注意到它，是在一个再普通不过的下午：{thing}看上去和往常没有区别，可数字不会骗人。此后三年，{org}用一种近乎固执的方式，把每一次{act}都记录在案，厚厚的表格摞起来有半人高。",
    "很多人以为{thing}只是一个技术问题。真正做过的人知道，它更像一场漫长的协商：{who}要在有限的时间里说服不同的人，解释清楚为什么现在必须{act}，又要承认哪些承诺短期内无法兑现。这种{adj}的工作，几乎没有掌声。",
    "在{place}，{who}把一天分成很多段。清晨先{act}，中午回到{org}核对前一天的记录，傍晚再去现场走一遍。看起来重复，实际上每一次都不一样，因为{thing}本身在变。{adj}的细节累积起来，才构成可以被信任的判断。",
    "关于{thing}，公开讨论里常常只剩两种声音：一种说它被高估了，一种说它被严重低估。{who}的立场介于两者之间。他们在{place}做了整整两年的跟踪，得出的结论并不漂亮，却足够诚实：效果存在，但远没有宣传中那么快。",
    "事情的起点很小。{place}附近一处{thing}出了问题，{who}被临时叫去处理。原本预计两周结束的工作，最后拖了七个月。{org}后来复盘时写下一句话：真正难的不是{act}，而是让所有相关的人在同一张时间表上等。",
    "如果只看报表，{thing}的数字是漂亮的。但{who}更在意那些报表之外的部分：因为{act}而多熬的夜，被反复推翻的方案，以及在{place}来来回回走过的路。{adj}的付出通常不会被统计，却决定了结果能不能站得住。",
    "在{org}的内部会议上，{who}说过一句不太客气的话：不要再用{adj}的说法安慰自己。{thing}的问题不会因为措辞变得温和就消失。于是团队重新回到{place}，从头{act}，把之前的假设一条条划掉。",
    "外界很少知道，{thing}的推进依赖大量{adj}的准备工作。{who}需要提前半年和{org}沟通，把预算、人员、时间窗口一项项谈妥。真正到了{place}动手的那天，反而显得安静，像什么大事都没发生。",
    "有一个细节值得记下来。{who}在{place}连续{act}了四十多天，最后一天却什么也没做，只是坐在台阶上看着{thing}。他说，前四十天是在解决问题，最后一天是在确认问题真的解决了。",
    "把{thing}交给{who}，是最省事也最容易出错的安排。省事在于责任清晰，容易出错在于，{thing}从来不只属于一个部门。{org}后来建立了一套联席机制，每个月在{place}碰一次头，逐项{act}。",
    "有人问{who}，做{thing}最难的部分是什么。回答是：承认自己判断错了。在{place}的那段时间，团队先后推翻过三个方案，每一次都要重新{act}。{adj}的反复让人疲惫，但也正是这些反复，让最后的结论经得起追问。",
    "{place}的居民起初并不买账。他们见过太多只做一半的工程，也听过太多{adj}的承诺。{who}没有急着解释，而是先{act}了三个月，把能看见的变化摆出来。等到第四次居民议事会，反对的声音才慢慢变成提问。",
    "{thing}这件事，{org}最初并不打算插手。转折出现在一次例行检查：{who}在{place}发现了被忽略的异常。报告递上去后，方案从一页纸扩到三十页，预算翻了四倍，唯一没变的是最初那条判断。",
    "从技术角度看，{thing}的路径已经很清楚。难的是组织。{who}在{org}内部花了将近一年，才把分散在几个部门的权限理清。期间{act}不得不暂停两次，每一次都意味着{adj}的时间成本。",
    "傍晚的{place}很安静。{who}收工前习惯再看一眼{thing}，确认数据没有异常才离开。这种{adj}的习惯保持了六年，没有写进任何制度，却成了团队默认的规矩。新人来了，第一件事就是学会这最后一眼。",
    "报告里最不起眼的一段，反而是最重要的。{who}用很平的语气写下：{thing}的改善是局部的、可逆的、需要持续投入的。这句话后来被{org}反复引用，因为它抵抗住了那种{adj}的乐观。",
    "在{place}工作的第三年，{who}开始带新人。他讲的第一课不是技术，而是耐心：{thing}不会因为你着急就变快。要想{act}，先学会在旁边的椅子上坐两个小时，什么也不做，只是观察。",
    "{org}曾经做过一次对照实验。两组人分别在{place}用不同方式{act}，半年后比较结果。差异没有想象中大，但有一点很明显：愿意长期记录的那一组，几乎不犯重复的错误。",
    "很多年后回看，{thing}的转折点并不在某次大会上，而在{place}一个普通的雨天。{who}撑伞站在那儿，忽然意识到之前的思路把因果搞反了。这个念头花了两周才被团队接受，却改变了后面所有的{act}。",
    "{who}不太喜欢用'突破'这个词。在他看来，{thing}的进展更像{adj}的堆叠：一次{act}解决一个小问题，一年下来解决一百个。{place}的变化就是这样发生的，慢，但很难被逆转。",
    "在{place}，{thing}几乎成了日常的一部分。人们不再讨论它，也不再抱怨它，只是默认它应该在那里。对{who}来说，这大概是最好的评价：一项工作做到最后，最好的结果是让人忘记它的存在。",
    "预算会上，{who}只讲了五分钟。他说，{thing}需要的不是更多钱，而是更明确的优先级。{org}沉默了一会儿，把原本排在末位的{act}提到了前面。这个决定后来被证明是那一年最划算的一次调整。",
    "从{place}往外看，能看到{thing}在不同尺度上的样子。{who}说，宏观数据告诉你方向，微观观察告诉你代价。两者之间那道缝，才是{adj}的现实所在，也是{org}每年最花力气去填的地方。",
    "{thing}的争议从来没有停过。支持者强调效率，反对者担心代价，{who}夹在中间，只能靠一次次{act}去逼近答案。{place}的实践证明，{adj}的措施往往比漂亮的方案更有效。",
    "有一段录音常被{org}拿来培训新人。录音里，{who}在{place}反复解释同一件事，语气平静，没有不耐烦。后来有人问他为什么不生气，他说：{thing}本来就难懂，急也没用。",
    "真正让{thing}落地的，不是某份{adj}的方案，而是一群愿意在{place}长期待下去的人。{who}把他们叫作'钉子'，因为不管风向怎么变，他们总在那里，一年一年地{act}。",
    "{thing}的数据每季度更新一次。{who}坚持在{place}手工核对其中一部分，理由是自动流程看不出'不对劲'。这种{adj}的笨办法，前后抓出过四次系统性错误，最后一次差点影响全年计划。",
    "夜里十一点，{place}只剩下一盏灯。{who}把当天的{act}记录整理完，关灯前在纸上写了一行字：{thing}比昨天好一点。第二天这张纸被同事看见，有人笑他矫情，也有人默默抄了一份。",
    "如果把{thing}当成一场短跑，几乎注定失败。{who}在{org}的年终总结里写道：我们真正擅长的，是在{place}这样的地方，把{adj}的改进坚持到第五年。这句话没有被删掉，尽管它不够振奋。",
    "{org}的会议室墙上挂着一张{place}的老照片。{who}说，每次争论到僵住，他就会抬头看一眼：照片里的{thing}还很粗糙，但已经能用了。这提醒他，{adj}的起点从来不是完美。",
]

ZH_DEFS = [
    "{t}指的是围绕{thing}展开的一整套判断与实践，它同时涉及技术、组织和人的耐心。",
    "简单说，{t}是回答'为什么{thing}在这里行不通、在别处却行得通'的那门手艺。",
    "{t}不是单一技术名词，而是一组关于{thing}的取舍：什么该做，什么暂时不做，代价由谁承担。",
    "可以把它理解成一个长期工程：{who}在{place}反复{act}，用时间换取可信的结论。",
    "{t}的核心问题只有一个——{thing}在真实条件下到底能稳定多久。",
]

ZH_QA = [
    "什么是{t}？",
    "{t}到底在解决什么问题？",
    "为什么{thing}总是被反复讨论？",
    "普通人怎么理解{t}？",
    "{t}最难的部分是什么？",
    "{t}和我们有什么关系？",
    "能不能用一句话说清{t}？",
    "{thing}为什么重要？",
]

ZH_A_FRAMES = [
    "这个问题可以从三个层面看。第一层是{thing}本身，它决定了可行性的边界；第二层是组织，{org}能不能把人和资源排进同一张表；第三层是时间，任何{adj}的改进都需要以年为单位衡量。{who}在{place}的经验是：先解决第一层，再用第二层托住它，最后才有资格谈第三层。",
    "说得直接一点，{t}要处理的是{thing}在真实环境里的不确定性。实验室里跑通不等于现场能用，{who}必须在{place}反复{act}，才能知道哪些假设站得住。这也是为什么{org}通常不愿意给出过于乐观的时间表。",
    "关键不在{thing}有多先进，而在于它能不能被稳定地重复。{who}常说，一次成功说明不了什么，能连续两年不崩，才算真的成了。为了这个标准，团队在{place}做了大量{adj}的基础工作。",
    "可以按这样的顺序理解：先明确{thing}要达成的具体指标，再评估{org}现有的能力，最后设计一条允许失败的路径。{who}在{place}的实践表明，允许失败的设计反而更容易成功，因为问题暴露得早。",
    "很多人会跳过前提直接问结果。事实上，{t}的前提有三个：数据是否可靠、责任是否清晰、时间是否给够。{org}在过去几年反复踩的坑，基本都能追溯到其中某一条没满足。",
    "换个说法：{thing}像一门需要长期练习的手艺。{who}在{place}带的学徒，第一年只做最基础的{act}，第二年才接触判断。这种安排看起来慢，却能减少后面{adj}的错误。",
    "最容易被忽略的是代价的分配。{thing}带来的好处通常集中在少数环节，成本却分散在很多人身上。{who}在{place}推动{act}时，最花时间的不是技术方案，而是把这件事讲清楚。",
    "如果只记一句话，那就是：{t}的成功率取决于它能否在{place}这样的普通场景里长期运转，而不是在演示时表现得多么漂亮。{who}对此有近乎固执的坚持。",
]

# --------------------------------------------------------------------------------------
# English building blocks
# --------------------------------------------------------------------------------------
EN_TOPICS = [
    dict(t="urban transit", who=["planners", "engineers", "bus drivers", "researchers", "city officials"],
         thing=["a light-rail corridor", "a bus lane", "a bike network", "an interchange", "a signal system"],
         act=["re-measure", "argue over", "build in stages", "inspect at night", "re-schedule"],
         adj=["crowded", "quietly efficient", "underrated", "expensive", "slow but solid"],
         place=["a junction in the old quarter", "the riverside district", "the edge of the university", "a station plaza"]),
    dict(t="climate adaptation", who=["hydrologists", "community workers", "forecasters", "teachers", "reporters"],
         thing=["extreme rainfall", "the heat island effect", "drainage pumps", "sponge-city features", "warning systems"],
         act=["monitor hourly", "drill evacuations", "re-check the numbers", "stress-test", "review the failures"],
         adj=["erratic", "muggy", "sudden", "quietly accumulating", "poorly understood"],
         place=["a low block near the river", "a subway entrance", "an old basement", "a wetland park"]),
    dict(t="machine learning", who=["engineers", "product managers", "linguists", "reviewers", "annotators"],
         thing=["a language model", "attention layers", "training corpora", "inference latency", "evaluation sets"],
         act=["retrain", "sample by hand", "analyse errors", "prune parameters", "ship gradually"],
         adj=["explainable", "lightweight", "robust", "generative", "bias-sensitive"],
         place=["a lab lit only by monitors", "a basement server room", "a shared desk", "a client's meeting room"]),
    dict(t="schooling", who=["homeroom teachers", "department heads", "new teachers", "parents", "counsellors"],
         thing=["tiered assignments", "lesson observations", "project work", "reading lists", "report cards"],
         act=["mark paper by paper", "explain twice", "redesign the unit", "visit families", "compare cohorts"],
         adj=["tedious", "patient", "uneven", "misread", "stubbornly concrete"],
         place=["a ninth-grade classroom", "the school library", "a staff room window", "a narrow lane on a home visit"]),
    dict(t="care work", who=["physicians", "head nurses", "therapists", "pharmacists", "families"],
         thing=["triage protocols", "follow-up files", "rehab plans", "medication reminders", "shift rotas"],
         act=["double-check", "log every item", "round on patients", "teach by hand", "stay overnight"],
         adj=["exhausting", "restrained", "gentle", "high-intensity", "rarely praised"],
         place=["a nurses' station at 3 a.m.", "a community clinic", "a rehab hall", "the end of a corridor"]),
    dict(t="farming", who=["extension officers", "growers", "co-op leaders", "soil scientists", "machine operators"],
         thing=["crop rotation", "drip lines", "organic matter", "grain prices", "drying equipment"],
         act=["walk every row", "harvest before rain", "test the soil", "cut costs", "work across counties"],
         adj=["damp", "heavy", "slow-growing", "forgotten", "grounded"],
         place=["a paddy at the village edge", "a drying yard", "a co-op warehouse", "terraces on the slope"]),
    dict(t="fisheries", who=["surveyors", "skippers", "farmers", "volunteers", "port dispatchers"],
         thing=["current data", "reef cover", "catch composition", "net pens", "tide tables"],
         act=["sample continuously", "fish at night", "clean regularly", "redraw boundaries", "log each haul"],
         adj=["salty", "sweltering", "vast", "overdrawn", "translucent"],
         place=["mudflats at low tide", "the fishing quay", "an offshore pen", "rocks below the lighthouse"]),
    dict(t="energy transition", who=["grid operators", "economists", "technicians", "policy analysts", "residents"],
         thing=["solar capacity", "battery storage", "time-of-use tariffs", "transmission corridors", "curtailment"],
         act=["balance in real time", "service units", "model the payback", "coordinate provinces", "retrofit"],
         adj=["intermittent", "clean", "expensive up front", "overhyped", "unspoken"],
         place=["a desert solar array", "wind turbines on a ridge", "a substation control room", "a rooftop"]),
    dict(t="translation", who=["translators", "linguists", "subtitle editors", "copy editors", "language teachers"],
         thing=["glossaries", "register shifts", "translation memory", "parallel texts", "review passes"],
         act=["compare line by line", "weigh options", "fix terminology", "rewrite for rhythm", "proofread late"],
         adj=["subtle", "ambiguous", "apt", "overlooked", "untranslatable"],
         place=["a desk under one lamp", "a dubbing booth", "a whiteboard in a meeting room", "a second-hand bookshop"]),
    dict(t="local history", who=["archivists", "historians", "curators", "oral-history collectors", "teachers"],
         thing=["county gazetteers", "old photographs", "recorded interviews", "genealogies", "place names"],
         act=["scan page by page", "cross-check", "build indexes", "restore context", "cite sources"],
         adj=["faded", "fragmentary", "silent", "misread", "precious"],
         place=["an archive vault", "a museum store", "stone steps before a shrine", "a broken stretch of wall"]),
    dict(t="attention and habit", who=["therapists", "researchers", "night editors", "students", "retired teachers"],
         thing=["attention span", "sleep rhythm", "emotional labour", "social comparison", "habit loops"],
         act=["log a week", "adjust slowly", "practice deliberately", "test repeatedly", "accept relapse"],
         adj=["small", "slow", "underrated", "hard to name", "honest"],
         place=["a bus stop at six", "a kitchen at midnight", "an empty track", "a desk by the window"]),
    dict(t="craft", who=["potters", "printmakers", "curators", "conservators", "apprentices"],
         thing=["glaze chemistry", "a carving knife", "mounting", "exhibition lighting", "pigment grain"],
         act=["test-fire again", "cut line by line", "adjust the lights", "clean carefully", "record recipes"],
         adj=["coarse", "warm", "restrained", "irreproducible", "quiet"],
         place=["a studio outside the ring road", "a gallery hall", "a kiln yard", "a converted factory"]),
    dict(t="food and seasons", who=["cooks", "buyers", "writers", "shopkeepers", "growers"],
         thing=["fermentation time", "heat control", "seasonal menus", "sourcing", "stock"],
         act=["taste again", "buy before dawn", "simmer slowly", "log each batch", "tweak the ratio"],
         adj=["sweet", "plain", "deep", "easily missed", "of the season"],
         place=["a market at dawn", "a shop down an alley", "a kitchen stove", "a pickle jar in the hills"]),
    dict(t="training and the body", who=["coaches", "sports doctors", "amateur runners", "teachers", "analysts"],
         thing=["training load", "recovery cycles", "movement patterns", "match footage", "heart-rate zones"],
         act=["review frame by frame", "progress gradually", "hold the intensity", "track for years", "debrief"],
         adj=["dull", "repetitive", "underrated", "solid", "punishing"],
         place=["a track at dawn", "a neighbourhood gym", "the stands", "a recovery room"]),
    dict(t="the night sky", who=["amateur astronomers", "observatory staff", "orbital engineers", "writers", "analysts"],
         thing=["light pollution", "magnitude", "orbital elements", "long exposures", "sensitivity"],
         act=["wait all night", "stack frames", "calibrate", "log the weather", "publish the data"],
         adj=["cold", "faint", "immense", "patient", "cloud-bound"],
         place=["a site outside the city", "a mountain observatory", "a rooftop telescope", "a desert array"]),
    dict(t="manufacturing", who=["materials engineers", "foremen", "inspectors", "buyers", "vocational teachers"],
         thing=["fatigue life", "tolerance", "heat-treatment curves", "alloy ratios", "surface finish"],
         act=["sample every batch", "pressure-test", "adjust the process", "trace lots", "validate small runs"],
         adj=["fractions of a millimetre", "silent", "overlooked", "stable", "costly"],
         place=["a loud workshop", "beside a tensile rig", "warehouse shelves", "a training lab"]),
    dict(t="data and privacy", who=["privacy officers", "designers", "lawyers", "researchers", "users"],
         thing=["data minimisation", "consent dialogs", "log retention", "de-identification", "access control"],
         act=["map every field", "probe the edges", "collect less", "audit quarterly", "disclose promptly"],
         adj=["hidden", "tedious", "necessary", "skipped", "expensive"],
         place=["a compliance table", "a cold aisle", "a buried settings page", "a support desk"]),
    dict(t="urban renewal", who=["architects", "long-time residents", "officials", "shopkeepers", "planners"],
         thing=["keep-renovate-demolish", "street grain", "public space", "business mix", "rent levels"],
         act=["visit every household", "negotiate", "phase the work", "consult publicly", "keep one wall"],
         adj=["weathered", "crowded and warm", "misjudged", "slowly changing", "contested"],
         place=["an old lane", "a wholesale market site", "a riverside warehouse", "a shoe-repair stall"]),
    dict(t="conservation", who=["rangers", "bird counters", "ecologists", "villagers", "volunteers"],
         thing=["habitat fragmentation", "migration corridors", "invasive species", "quadrat surveys", "camera traps"],
         act=["patrol for years", "count point by point", "wait patiently", "talk door to door", "build records"],
         adj=["hushed", "slowly recovering", "fragile", "ignored", "stubborn"],
         place=["a firebreak on the ridge", "reeds by the marsh", "secondary forest behind the village", "a shallow bend"]),
]

EN_FRAMES = [
    "The change at {place} did not happen overnight. {who} first noticed it on an unremarkable afternoon: {thing} looked exactly as it always had, but the numbers disagreed. Over the next three years, the team at {org} recorded every {act} with something close to obstinacy, until the spreadsheets stood half a metre high.",
    "Most people assume {thing} is a technical problem. Anyone who has actually done the work knows it is closer to a long negotiation: {who} have to convince different people, in limited time, that {act} cannot wait, while admitting which promises will not be kept this year. That kind of {adj} labour rarely earns applause.",
    "At {place}, {who} divide the day into segments. They {act} at first light, return to {org} at noon to reconcile the previous day's records, then walk the site again in the evening. It looks repetitive. It is not, because {thing} itself keeps moving, and only the accumulation of {adj} detail produces a judgement worth trusting.",
    "Public debate about {thing} has collapsed into two positions: that it is overrated, or that it is badly undervalued. The people at {place} sit somewhere between. Two years of tracking produced a conclusion that is not flattering but is honest: the effect is real, and much slower than the brochures suggest.",
    "It began with something small. A {thing} near {place} failed, and {who} were pulled in to deal with it. The job was scoped at two weeks and took seven months. In the review, someone at {org} wrote a single line: the hard part was never {act}; it was getting everyone onto the same timetable.",
    "On paper, the numbers for {thing} look excellent. {who} care more about what the numbers leave out: the nights spent {act}, the plans revised three times, the distance walked back and forth across {place}. That {adj} work is never counted, and it is the reason the result holds.",
    "In an internal meeting, {who} said something impolite: stop comforting ourselves with {adj} language. The problem with {thing} does not disappear because we describe it gently. The team went back to {place} and started over, striking out assumptions one at a time.",
    "Outsiders rarely see how much {adj} preparation {thing} requires. {who} spend six months with {org} agreeing on budgets, staffing and windows of opportunity. The day the work actually starts at {place} is strangely quiet, as if nothing important were happening.",
    "One detail is worth keeping. {who} spent forty consecutive days {act} at {place}, then did nothing on the last day but sit on the steps and watch {thing}. The first forty days were for solving the problem, he said. The last day was for confirming it had actually been solved.",
    "Handing {thing} to a single owner is the easiest arrangement and the most fragile. It is clean on paper, and {thing} has never belonged to one department. {org} eventually built a standing group that meets monthly at {place} to {act} item by item.",
    "Someone asked {who} what the hardest part of {thing} was. The answer: admitting a wrong call. At {place} the team overturned three plans in a row, and each reversal meant starting the {act} again. The {adj} repetition was exhausting, and it is also why the final conclusion survives questioning.",
    "Residents near {place} were unimpressed at first. They had seen too many half-finished projects and heard too many {adj} promises. {who} did not argue. They {act} for three months and put the visible changes on the table. By the fourth residents' meeting, the objections had turned into questions.",
    "{thing} was not originally {org}'s problem. The turning point came during a routine inspection, when {who} found something anomalous at {place}. The report went up the chain, the plan grew from one page to thirty, the budget quadrupled, and the only thing that did not change was the original judgement.",
    "Technically, the path for {thing} is now clear. Organisationally it is not. {who} needed almost a year inside {org} just to untangle who owned what. Twice the {act} had to pause, and each pause carried a {adj} cost measured in months.",
    "Evening at {place} is quiet. Before leaving, {who} always take one more look at {thing} to confirm nothing is off. The habit has held for six years, appears in no policy document, and has become the team's unwritten rule. Newcomers learn it before they learn anything else.",
    "The least conspicuous paragraph in the report mattered most. {who} wrote, plainly, that the improvement in {thing} is partial, reversible, and dependent on continued investment. {org} quoted that line for years, because it resisted the {adj} optimism of everything around it.",
    "In the third year at {place}, {who} began training newcomers. The first lesson was not technical. {thing} will not speed up because you are in a hurry, he said. If you want to {act}, learn to sit in a chair beside it for two hours and simply watch.",
    "{org} once ran a controlled comparison. Two groups worked at {place} using different methods to {act}; after six months the gap was smaller than expected. But one difference stood out: the group that kept thorough records almost never repeated its own mistakes.",
    "Looking back years later, the turning point for {thing} was not a conference. It was an ordinary rainy afternoon at {place}, when {who} stood under an umbrella and realised the causal story had been backwards. It took two weeks for the team to accept, and it changed every subsequent {act}.",
    "{who} dislike the word breakthrough. Progress in {thing}, they say, looks more like {adj} accumulation: one {act} solves one small problem, a hundred of them make a year. That is how {place} changed. Slowly, and almost irreversibly.",
    "At {place}, {thing} has become ordinary. People no longer discuss it, or complain about it; they simply assume it will be there. For {who}, that is the best available review: work done so well that its existence goes unnoticed.",
    "At the budget meeting, {who} spoke for five minutes. {thing}, they said, does not need more money; it needs a clearer priority. {org} was quiet for a moment, then moved the {act} from the bottom of the list to the top. It turned out to be the cheapest decision of the year.",
    "From {place} you can see {thing} at several scales at once. Macro data tells you the direction, {who} says, and close observation tells you the price. The gap between those two is where {adj} reality lives, and it is where {org} spends most of its energy.",
    "The argument over {thing} never really ends. Supporters cite efficiency, opponents cite cost, and {who} sit in between, trying to approach an answer through repeated {act}. What {place} has demonstrated is that {adj} measures usually beat elegant plans.",
    "There is a recording that {org} uses to train new staff. In it, {who} explains the same point at {place}, over and over, in a level voice. Asked later why he never lost patience, he said: {thing} is genuinely hard to understand. Being annoyed will not help.",
    "What actually made {thing} work was not an {adj} strategy document but a group of people willing to stay at {place} for years. {who} calls them nails, because whatever the wind does, they are still there, {act} season after season.",
    "Data on {thing} refreshes quarterly. {who} still check part of it by hand at {place}, on the grounds that automated pipelines cannot see when something simply feels wrong. The {adj} method has caught four systemic errors, the last of which nearly derailed the annual plan.",
    "At eleven at night, only one light is on at {place}. {who} finish the day's {act} log, and before switching off write a line on a scrap of paper: {thing} is slightly better than yesterday. A colleague saw it the next morning. One laughed; another quietly copied it.",
    "Treated as a sprint, {thing} almost always fails. In the year-end note, {who} wrote: what we are actually good at is holding a {adj} improvement at {place} for five years. The sentence survived editing, even though it is not inspiring.",
    "An old photograph of {place} hangs in the meeting room at {org}. When an argument stalls, {who} looks up at it: the {thing} in the picture is crude, but it already worked. It is a reminder that {adj} beginnings are never polished.",
    "What is easy to miss is how the costs are distributed. The benefits of {thing} concentrate in a few places, while the burden spreads across many people. Pushing {act} at {place}, {who} found that explaining this took far longer than designing it.",
    "If you remember one sentence, make it this: {thing} succeeds only when it can run for years in ordinary places like {place}, not when it performs well in a demonstration. {who} are stubborn about this, and they are right to be.",
]

EN_DEFS = [
    "{t} refers to a set of judgements and practices built around {thing}; it involves technique, organisation, and patience at the same time.",
    "Put simply, {t} is the craft of explaining why {thing} fails here and works there.",
    "{t} is not a single technique but a series of trade-offs about {thing}: what to do now, what to defer, and who absorbs the cost.",
    "Think of it as a long project in which {who} repeatedly {act} at {place}, trading time for conclusions that can be trusted.",
    "The central question of {t} is narrow: how long {thing} can hold up under real conditions.",
]

EN_QA = [
    "What is {t}?",
    "What problem does {t} actually solve?",
    "Why does {thing} keep coming up?",
    "How should an ordinary person think about {t}?",
    "What is the hardest part of {t}?",
    "Why does {thing} matter?",
    "Can you explain {t} in one sentence?",
    "Where does {t} usually go wrong?",
]

EN_A_FRAMES = [
    "There are three layers to this. The first is {thing} itself, which sets the limits of what is possible. The second is organisation: whether {org} can put people and resources on the same timetable. The third is time, because any {adj} improvement has to be measured in years. The lesson from {place} is to settle the first, let the second hold it up, and only then talk about the third.",
    "Bluntly, {t} is about handling the uncertainty of {thing} in real conditions. Working in a lab is not the same as working on site; {who} have to {act} at {place} repeatedly before they know which assumptions hold.",
    "The issue is not how advanced {thing} is, but whether it can be repeated reliably. One success proves little, {who} says; two years without collapse is a different claim. Getting there required a great deal of {adj} groundwork at {place}.",
    "A useful order is this: define the specific target for {thing}, assess what {org} can actually do, then design a path that is allowed to fail. Practice at {place} suggests that failure-tolerant designs succeed more often, because problems show up early.",
    "Most people skip the preconditions and jump to outcomes. {t} has three: reliable data, clear ownership, and enough time. Almost every mistake {org} made over the past few years traces back to one of them.",
    "Another way to put it: {thing} is a craft that requires long practice. Apprentices at {place} spend the first year doing only basic {act}, and only in the second year start making judgements. It looks slow, and it removes a great deal of {adj} error later.",
    "The part people overlook is how costs are shared. The benefits of {thing} cluster in a few places, while the costs spread across many. When pushing {act} at {place}, {who} found that explaining this took longer than the design itself.",
    "If you keep one sentence: {t} succeeds when it can run for years in ordinary places like {place}, not when it looks impressive in a demo. {who} are immovable on that point.",
]

# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------
def zh_para(tp, rng):
    frame = rng.choice(ZH_FRAMES)
    adj = rng.choice(tp["adj"])
    if "{adj}的" in frame:
        adj = adj[:-1] if adj.endswith("的") else adj
    return frame.format(
        place=rng.choice(tp["place"]), who=rng.choice(tp["who"]), thing=rng.choice(tp["thing"]),
        act=rng.choice(tp["act"]), org=rng.choice(tp["org"]), adj=adj, t=tp["t"])

def zh_article(tp, rng, n_para=None):
    n = n_para or rng.randint(9, 15)
    head = rng.choice([
        "{p}：{a}年的一份现场记录", "{p}的另一面", "关于{p}，{a}年被忽略的细节",
        "{p}纪事：从{a}年到今天", "{p}为什么慢", "{p}的三种代价",
        "在{p}待了{a}年之后，我才明白{p}", "{p}：一份没有结论的说明",
    ]).format(p=tp["t"], a=rng.choice([2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]))
    body = [zh_para(tp, rng) for _ in range(n)]
    tail = rng.choice([
        "写到这里仍然没有答案，但至少有一点可以确认：{thing}的变化是真实的，只是比所有人预想的都要慢。",
        "如果把这件事交给下一个人，我只想留一句话：先去{place}待够三个月，再决定要不要改。",
        "最后一个细节来自{who}的原话——{thing}从来不缺方案，缺的是愿意把它做完的人。",
        "这篇记录没有结论。{org}的下一份报告会在明年春天发布，届时也许会有更清楚的答案。",
    ]).format(thing=rng.choice(tp["thing"]), place=rng.choice(tp["place"]),
              who=rng.choice(tp["who"]), org=rng.choice(tp["org"]))
    return "【中文】" + head + "。" + "".join(body) + tail + "【结束】"

def en_para(tp, rng):
    return rng.choice(EN_FRAMES).format(
        place=rng.choice(tp["place"]), who=rng.choice(tp["who"]), thing=rng.choice(tp["thing"]),
        act=rng.choice(tp["act"]), org=rng.choice(["the department", "the institute", "the office", "the team"]),
        adj=rng.choice(tp["adj"]), t=tp["t"])

def en_article(tp, rng, n_para=None):
    n = n_para or rng.randint(8, 13)
    head = rng.choice([
        "{P}: notes from the field, {Y}", "The other side of {P}", "What {Y} got wrong about {P}",
        "{P}, three costs later", "Why {P} is slow", "A year at {L}",
    ]).format(P=tp["t"].title(), Y=rng.choice([2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]),
              L=rng.choice(tp["place"]))
    body = [en_para(tp, rng) for _ in range(n)]
    tail = rng.choice([
        "There is no conclusion here. The next report is due in spring, and it may say something clearer.",
        "If this work passes to someone else, I would leave one instruction: spend three months at {L} before changing anything.",
        "The last detail is {W}'s own sentence: {T} has never lacked plans. It has lacked people willing to finish them.",
    ]).format(L=rng.choice(tp["place"]), W=rng.choice(tp["who"]), T=rng.choice(tp["thing"]))
    return "【English】" + head + ". " + " ".join(body) + " " + tail + "【end】"

def build():
    rng = random.Random(7)
    zh, en, dialog = [], [], []

    # Chinese articles
    for i in range(1500):
        tp = ZH_TOPICS[i % len(ZH_TOPICS)]
        art = zh_article(tp, rng, rng.randint(9, 16))
        zh.append({"id": f"zh-{i:04d}", "topic": tp["t"], "chars": len(art), "text": art})

    # English articles
    for i in range(1500):
        tp = EN_TOPICS[i % len(EN_TOPICS)]
        art = en_article(tp, rng, rng.randint(9, 14))
        en.append({"id": f"en-{i:04d}", "topic": tp["t"], "chars": len(art), "text": art})

    # Dialogue pairs (bilingual) -- teach the model the chat format
    for i in range(1800):
        tp = ZH_TOPICS[i % len(ZH_TOPICS)]
        q = rng.choice(ZH_QA).format(t=tp["t"], thing=rng.choice(tp["thing"]))
        a = rng.choice(ZH_A_FRAMES + ZH_DEFS).format(
            t=tp["t"], thing=rng.choice(tp["thing"]), who=rng.choice(tp["who"]),
            place=rng.choice(tp["place"]), act=rng.choice(tp["act"]),
            org=rng.choice(tp["org"]), adj=rng.choice(tp["adj"]))
        dialog.append({"lang": "zh", "q": q, "a": a})
    for i in range(1800):
        tp = EN_TOPICS[i % len(EN_TOPICS)]
        q = rng.choice(EN_QA).format(t=tp["t"], thing=rng.choice(tp["thing"]))
        a = rng.choice(EN_A_FRAMES + EN_DEFS).format(
            t=tp["t"], thing=rng.choice(tp["thing"]), who=rng.choice(tp["who"]),
            place=rng.choice(tp["place"]), act=rng.choice(tp["act"]),
            org=rng.choice(["the department", "the institute", "the office", "the team"]),
            adj=rng.choice(tp["adj"]))
        dialog.append({"lang": "en", "q": q, "a": a})

    for name, rows in [("corpus_zh.jsonl", zh), ("corpus_en.jsonl", en), ("dialog.jsonl", dialog)]:
        with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build the training stream. Articles first pass, then shuffled mix, dialogue last (so
    # the model ends training strongly primed on the chat format).
    stream = []
    for r in zh:
        stream.append(r["text"] + "\n")
    for r in en:
        stream.append(r["text"] + "\n")
    mix = [r["text"] for r in zh[::2]] + [r["text"] for r in en[::2]]
    rng.shuffle(mix)
    stream.extend(x + "\n" for x in mix)
    for d in dialog:
        if d["lang"] == "zh":
            stream.append(f"用户：{d['q']}\n助手：{d['a']}\n【结束】\n")
        else:
            stream.append(f"User: {d['q']}\nAssistant: {d['a']}\n[end]\n")

    text = "".join(stream)
    with open(os.path.join(DATA, "train.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    print("zh articles:", len(zh), "avg chars:", sum(r["chars"] for r in zh)//len(zh))
    print("en articles:", len(en), "avg chars:", sum(r["chars"] for r in en)//len(en))
    print("dialog pairs:", len(dialog))
    print("train stream chars:", len(text))
    print("unique chars:", len(set(text)))

if __name__ == "__main__":
    build()
