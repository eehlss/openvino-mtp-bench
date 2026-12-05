import re, json, subprocess, tempfile, os, sys, resource
SUFFIX_ANS = "\n\nThink it through, then end your reply with a final line of the form: ANSWER: <answer>"
def final_text(t):
    # strip thinking block if present; returns (text, thinking_closed)
    if "</think>" in t: return t.split("</think>")[-1].strip(), True
    return t.strip(), ("<think>" not in t and "Thinking Process" not in t[:40])
def ans_line(t):
    m=re.findall(r"ANSWER:\s*(.+)", t)
    return m[-1].strip() if m else None
def nums(s): return [float(x.replace(",","")) for x in re.findall(r"-?\d[\d,]*\.?\d*", s or "")]
def chk_num(exp):
    def f(t):
        a=ans_line(t); n=nums(a) if a else []
        return 1.0 if n and abs(n[0]-exp)<1e-6 else 0.0
    return f
def chk_word(exp):
    def f(t):
        a=ans_line(t)
        return 1.0 if a and re.search(r"\b"+re.escape(exp)+r"\b", a, re.I) else 0.0
    return f
def code_block(t):
    m=re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
    return m[-1] if m else t
def run_tests(code, tests):
    src=code+"\n\n"+tests+"\nprint('ALLPASS')\n"
    with tempfile.TemporaryDirectory() as d:
        p=os.path.join(d,"t.py"); open(p,"w").write(src)
        def lim():
            resource.setrlimit(resource.RLIMIT_AS,(1<<30,1<<30)); resource.setrlimit(resource.RLIMIT_CPU,(10,10))
        try:
            r=subprocess.run([sys.executable,"-I",p],cwd=d,capture_output=True,text=True,timeout=15,env={"PATH":"/usr/bin"},preexec_fn=lim)
            return 1.0 if "ALLPASS" in r.stdout else 0.0
        except Exception: return 0.0
def chk_code(tests):
    return lambda t: run_tests(code_block(t), tests)
def json_obj(t):
    m=re.findall(r"```(?:json)?\n(.*?)```", t, re.S)
    s=m[-1] if m else t
    i,j=s.find("{"),s.rfind("}")
    try: return json.loads(s[i:j+1])
    except Exception: return None
def chk_json(exp):
    def norm(v):
        if isinstance(v,list): return sorted(json.dumps(norm(x),sort_keys=True) for x in v)
        if isinstance(v,dict): return {k:norm(x) for k,x in v.items()}
        if isinstance(v,str): return v.strip().lower()
        if isinstance(v,float) and v==int(v): return int(v)
        return v
    def f(t):
        o=json_obj(t)
        if not isinstance(o,dict): return 0.0
        ok=sum(1 for k,v in exp.items() if k in o and norm(o[k])==norm(v))
        return ok/len(exp)
    return f
def sents(t): return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
def chk_if1(t):
    s=sents(t); return 1.0 if len(s)==3 and all("blue" in x.lower() for x in s) and "," not in t else 0.0
def chk_if2(t):
    ls=[l.strip() for l in t.strip().splitlines() if l.strip()]
    return 1.0 if len(ls)==5 and all(re.match(r"^\d+[.)]\s+[a-z ]+$",l) for l in ls) else 0.0
def chk_if3(t):
    t=t.strip(); w=t.split()
    return 1.0 if t==t.upper() and t.endswith("!") and 1<=len(w)<=12 and len(sents(t))==1 else 0.0
def chk_if4(t):
    ls=[l.strip() for l in t.strip().splitlines() if l.strip()]
    return 1.0 if len(ls)==2 and len(ls[0].split())==4 and len(ls[1].split())==6 else 0.0
def chk_facts(facts, maxw=45):
    def f(t):
        tl=t.lower(); n=sum(1 for alts in facts if any(a in tl for a in alts))
        return n/len(facts) if len(t.split())<=maxw else 0.5*n/len(facts)
    return f
def chk_vis(pairs):
    def f(t):
        a=(ans_line(t) or "").lower()
        return sum(1 for p in pairs if re.search(p,a))/len(pairs)
    return f

ITEMS=[]
def add(cat,id_,prompt,check,image=None): ITEMS.append(dict(cat=cat,id=id_,prompt=prompt,check=check,image=image))
# math
add("math","m1","Each pencil costs the same. Three pencils cost $1.20. How much do 25 pencils cost, in dollars?"+SUFFIX_ANS,chk_num(10))
add("math","m2","A train travels at 90 km/h for 2 hours and 20 minutes. How many kilometres does it cover?"+SUFFIX_ANS,chk_num(210))
add("math","m3","Solve for x: 3x + 7 = 2x + 19."+SUFFIX_ANS,chk_num(12))
add("math","m4","A tank holds 480 litres and is 3/8 full. 60 litres are added, then 25% of the contents are removed. How many litres remain?"+SUFFIX_ANS,chk_num(180))
add("math","m5","What is the sum of all integers from 1 to 50 that are divisible by 3 or by 5?"+SUFFIX_ANS,chk_num(593))
add("math","m6","Three numbers have a mean of 14. The first two are 10 and 15. What is the third number?"+SUFFIX_ANS,chk_num(17))
# logic
add("logic","l1","Alice is taller than Bob. Bob is taller than Carol. Dana is shorter than Carol. Who is the second tallest of the four? Answer with a name."+SUFFIX_ANS,chk_word("Bob"))
add("logic","l2","All bloops are razzies. All razzies are lazzies. Some lazzies are zonks. Can we conclude that all bloops are lazzies? Answer yes or no."+SUFFIX_ANS,chk_word("yes"))
add("logic","l3","Five boxes sit in a row in positions 1 to 5 from left to right: red, blue, green, yellow, white. The red box is somewhere to the left of the blue box. The green box is immediately to the right of the blue box. The yellow box is in position 1. The white box is not in position 5. Which colour box is in position 5?"+SUFFIX_ANS,chk_word("green"))
add("logic","l4","If today is Wednesday, what day of the week will it be 100 days from now?"+SUFFIX_ANS,chk_word("Friday"))
add("logic","l5","A farmer has 17 sheep. All but 9 run away. How many sheep are left?"+SUFFIX_ANS,chk_num(9))
# code
CODE_SUF="\n\nReturn only the complete Python function in a single ```python code block."
add("code","c1","Write a Python function is_palindrome(s) that returns True if the string s reads the same forwards and backwards, ignoring case and any non-alphanumeric characters."+CODE_SUF,
    chk_code("assert is_palindrome('A man, a plan, a canal: Panama')\nassert not is_palindrome('hello')\nassert is_palindrome('')\nassert is_palindrome('No lemon, no melon')\nassert not is_palindrome('ab')"))
add("code","c2","Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs and returns a list of merged overlapping intervals (as lists) sorted by start. Intervals that touch (end equals next start) count as overlapping."+CODE_SUF,
    chk_code("assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\nassert merge_intervals([[5,7],[1,2]])==[[1,2],[5,7]]\nassert merge_intervals([[1,10],[2,3]])==[[1,10]]"))
add("code","c3","Write a Python function word_freq(text) that returns a dict mapping each lowercase word to its count. Words are maximal runs of letters a-z/A-Z; everything else is a separator."+CODE_SUF,
    chk_code("assert word_freq('The cat, the HAT!')=={'the':2,'cat':1,'hat':1}\nassert word_freq('')=={}\nassert word_freq('a1b')=={'a':1,'b':1}"))
add("code","c4","Write a Python function fizzbuzz_list(n) that returns a list of strings for 1..n: 'FizzBuzz' for multiples of 15, 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, otherwise the number as a string."+CODE_SUF,
    chk_code("assert fizzbuzz_list(15)[-1]=='FizzBuzz'\nassert fizzbuzz_list(5)==['1','2','Fizz','4','Buzz']\nassert fizzbuzz_list(0)==[]\nassert fizzbuzz_list(6)[5]=='Fizz'"))
add("code","c5","Write a Python function second_largest(nums) that returns the second largest distinct value in a list of numbers, or None if there are fewer than two distinct values."+CODE_SUF,
    chk_code("assert second_largest([1,2,3])==2\nassert second_largest([5,5,5]) is None\nassert second_largest([])is None\nassert second_largest([3,1,3,2])==2\nassert second_largest([-1,-5])==-5"))
# json
JS="\n\nReturn only a JSON object with exactly these keys, no commentary."
add("json","j1","Extract from this text: 'Invoice #4821 issued 2026-03-14 to Northwind Traders. Items: 3 widgets at 4.50 each, 2 gadgets at 10.00 each. Shipping 5.00.'\nKeys: invoice_number (integer), issue_date (YYYY-MM-DD), customer (string), total (number: items plus shipping)."+JS,
    chk_json({"invoice_number":4821,"issue_date":"2026-03-14","customer":"Northwind Traders","total":38.5}))
add("json","j2","Extract from this text: 'Maria Lopez, 34, is a civil engineer in Valencia who speaks Spanish, English and Catalan.'\nKeys: name (string), age (integer), profession (string), city (string), languages (list of strings)."+JS,
    chk_json({"name":"Maria Lopez","age":34,"profession":"civil engineer","city":"Valencia","languages":["Spanish","English","Catalan"]}))
add("json","j3","Extract from this text: 'The product review is scheduled for Tuesday 9 June 2026 at 14:30 in Room B12, attended by Omar, Priya and Lena.'\nKeys: event (string), date (YYYY-MM-DD), time (HH:MM, 24h), room (string), attendees (list of strings)."+JS,
    chk_json({"event":"product review","date":"2026-06-09","time":"14:30","room":"B12","attendees":["Omar","Priya","Lena"]}))
add("json","j4","Extract from this text: 'Order 77: two red scarves (size M) and one blue hat (size L).'\nKeys: order_id (integer), items (list of objects with keys item, color, size, quantity (integer))."+JS,
    chk_json({"order_id":77,"items":[{"item":"scarf","color":"red","size":"M","quantity":2},{"item":"hat","color":"blue","size":"L","quantity":1}]}))
# instruction following
add("instr","i1","Write exactly three sentences about the ocean. Each sentence must contain the word 'blue'. Do not use any commas.",chk_if1)
add("instr","i2","List exactly 5 fruits as a numbered list (1. to 5.), all in lowercase letters, with no other text.",chk_if2)
add("instr","i3","Reply with a single sentence about coffee, written entirely in capital letters, at most 12 words long, ending with an exclamation mark.",chk_if3)
add("instr","i4","Write a two-line poem about rain. The first line must have exactly 4 words and the second line exactly 6 words. Output nothing else.",chk_if4)
# summaries
SUM="\n\nSummarize in at most 40 words."
add("summary","s1","The town council of Eastvale voted 7-2 on Monday to build a new library on Mill Street. Construction will begin in March 2027 and cost 4.2 million dollars, funded mostly by a state grant. Opponents said the money should go to road repairs."+SUM,
    chk_facts([["7-2","seven"],["mill street"],["march 2027"],["4.2"],["grant"]]))
add("summary","s2","Researchers at the fictional Harbor Institute planted 400 mangrove seedlings along 3 km of coast in 2025. After a year 78 percent survived. The project, led by Dr. Imani Okoye, found that seedlings near freshwater streams survived better than those on open sand."+SUM,
    chk_facts([["400"],["78"],["okoye"],["freshwater","fresh water"],["3 km","three kilomet","3 kilomet"]]))
add("summary","s3","The Orion bakery opened in 2019 with two employees and now has fourteen. It sells sourdough, rye and seeded loaves, and its Saturday queue often reaches the street. In 2026 the owner, Pavel, announced a second shop in the harbour district opening in June."+SUM,
    chk_facts([["2019"],["fourteen","14"],["sourdough"],["pavel"],["second shop","second location","second bakery","second store","new shop"],["june"]]))
# vision
VS="\n\nEnd your reply with a final line of the form: ANSWER: <answer>"
add("vision","v1","How many red circles and how many blue squares are in this image? Give the final line as: ANSWER: circles=<n>, squares=<m>"+"",chk_vis([r"circles\s*=\s*5",r"squares\s*=\s*3"]),image="v1.png")
add("vision","v2","What is the total amount shown on this invoice image?"+VS,chk_vis([r"38\.50|38\.5\b"]),image="v2.png")
add("vision","v3","In this bar chart, which bar is tallest and what is its value?"+VS+" (format: ANSWER: <letter>=<value>)",chk_vis([r"\bb\b",r"\b30\b"]),image="v3.png")
add("vision","v4","What colour is the middle box in this image (left, middle, right)?"+VS,chk_vis([r"yellow"]),image="v4.png")
