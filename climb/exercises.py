"""Small worked exercises. The generator does not read benchmark or model output."""
import itertools
import math
import random
from dataclasses import dataclass

SEED = 723509
NAMES = (
    "Aisha Amal Andres Anya Bao Ben Bridget Carmen Chloe Colin Diego Divya Eden Elena Emma "
    "Fatima Felix Grace Hana Haruto Hugo Imani Ingrid Ivan Jackie Jacob Jasmine Javier Jean "
    "Kai Kofi Leah Luis Mei Mina Mo Noah Omar Owen Priya Ravi Ren Rosa Ruth Sam Sara Sky "
    "Tariq Theo Uma Vikram Wendy Xiang Yara Zoe"
).split()
ITEMS = (
    "apples beads books buttons candles cards cups erasers flowers folders magnets marbles "
    "markers notebooks oranges pencils pens postcards posters ribbons rocks shells socks "
    "stamps stickers stones tickets tiles tokens towels toys"
).split()
KINDS = (
    "inventory",
    "groups",
    "budget",
    "price",
    "average",
    "mixture",
    "rect",
    "remainder",
    "rate",
    "time",
    "age",
    "share",
    "linear",
    "series",
    "pair",
    "fraction",
    "median",
    "score",
    "unit",
    "area",
    "choice",
    "update",
    "order",
    "three_days",
)


@dataclass(frozen=True)
class Example:
    kind: str
    question: str
    reasoning: str
    answer: int

    def format(self, style):
        if style == 0:
            return f"Question: {self.question}\nAnswer: {self.reasoning}\nThe answer is {self.answer}."
        if style == 1:
            return f"{self.question}\n\n{self.reasoning}\n\\boxed{{{self.answer}}}"
        if style == 2:
            return f"Problem: {self.question}\nSolution: {self.reasoning}\nResult: {self.answer}"
        return f"{self.question}\n{self.reasoning}\nFinal answer: {self.answer}"


def generate(kind, rng):
    r = rng.randint
    p, q, s = rng.sample(NAMES, 3)
    item, other = rng.sample(ITEMS, 2)
    if kind == "inventory":
        a, b, c = r(3, 28), r(4, 40), r(2, 5)
        n = r(2, a * b - 2)
        question = (
            f"{p} has {a} boxes with {b} {item} in each box, plus {c} loose {item}. "
            f"After giving {q} {n} of the {item}, how many does {p} have left?"
        )
        reasoning = (
            f"The boxes hold {a} × {b} = {a*b}. Including the loose ones gives {a*b+c}. "
            f"Subtract the gift to get {a*b+c} - {n} = {a*b+c-n}."
        )
        answer = a * b + c - n
        assert answer + n == sum([b] * a) + c
    elif kind == "groups":
        a, b, c = r(3, 22), r(3, 37), r(3, 43)
        question = (
            f"After setting aside {c} {item}, {p} divides the rest evenly among {a} teams. "
            f"There were {a*b+c} {item} initially. How many does each team get?"
        )
        reasoning = (
            f"Remove the reserved {item} first. {a*b+c} - {c} = {a*b}. "
            f"Sharing equally gives {a*b} / {a} = {b} per team."
        )
        answer = b
        assert divmod(a * b + c - c, a) == (answer, 0)
    elif kind == "budget":
        a, b, c, d = r(2, 15), r(2, 29), r(2, 9), r(2, 12)
        change = r(1, 55)
        paid = a * b + c * d + change
        question = (
            f"{p} buys {a} {item} for {b} dollars each and {c} {other} for {d} dollars "
            f"each. There is no tax. How much change in dollars comes back from {paid} dollars?"
        )
        reasoning = (
            f"The {item} cost {a} × {b} = {a*b} dollars and the {other} cost "
            f"{c} × {d} = {c*d} dollars. The change is {paid} - {a*b} - {c*d} = {change} dollars."
        )
        answer = change
        assert paid - answer == sum([b] * a + [d] * c)
    elif kind == "price":
        price, percent, n = r(2, 38) * 20, r(1, 16) * 5, r(2, 9)
        cut = price * percent // 100
        question = (
            f"Each of {n} identical chairs normally costs {price} dollars. "
            f"A sale takes {percent}% off each one. What is the total price in dollars before tax?"
        )
        answer = n * (price - cut)
        reasoning = (
            f"The discount per chair is {price} × {percent}/100 = {cut} dollars. "
            f"Each now costs {price-cut} dollars. The total is {n} × {price-cut} = {answer} dollars."
        )
        assert 100 * answer == n * price * (100 - percent)
    elif kind == "average":
        n = r(3, 7)
        a = [r(10, 72) for _ in range(n - 1)]
        target = (sum(a) + r(15, 96)) // n
        question = (
            f"{p} reads an average of {target} pages a day for {n} days. "
            f"The daily counts for the first {n-1} days are {', '.join(map(str, a))}. "
            "How many pages were read on the last day?"
        )
        answer = n * target - sum(a)
        reasoning = (
            f"The total is {n} × {target} = {n*target} pages. The earlier counts sum to "
            f"{sum(a)}. That leaves {n*target} - {sum(a)} = {answer} pages."
        )
        assert sum(a + [answer]) / n == target
    elif kind == "mixture":
        a, b, c, d = r(2, 11), r(13, 27), r(3, 70), r(3, 50)
        total, value = c + d, a * c + b * d
        question = (
            f"A theater sold {total} tickets. Child tickets cost {a} dollars and adult tickets "
            f"cost {b} dollars. Receipts were {value} dollars. How many adult tickets were sold?"
        )
        reasoning = (
            f"At the child price all tickets would bring in {total*a} dollars. "
            f"The extra {value-total*a} dollars comes from paying {b-a} dollars more per adult. "
            f"So {value-total*a} / {b-a} = {d} adult tickets."
        )
        answer = d
        assert (value - total * a) // (b - a) == answer
    elif kind == "rect":
        w, length = r(3, 95), r(3, 95)
        perimeter = 2 * (length + w)
        question = (
            f"A rectangular garden has perimeter {perimeter} meters and one side measures "
            f"{w} meters. What is the area in square meters?"
        )
        answer = length * w
        reasoning = (
            f"The sum of two adjacent sides is {perimeter}/2 = {length+w}. The other side is "
            f"{length+w} - {w} = {length}. Multiplying the sides gives {w} × {length} = {answer} square meters."
        )
        assert 2 * (answer // w + w) == perimeter
    elif kind == "remainder":
        a, b = r(15, 900), r(3, 31)
        x, y = divmod(a, b)
        question = (
            f"{p} wants to put {a} {item} into bags holding at most {b} each. "
            "What is the minimum number of bags needed to hold them all?"
        )
        answer = x + int(y > 0)
        reasoning = f"Dividing {a} by {b} gives {x} full bags with {y} left over. " + (
            "The leftovers need one more bag." if y else "No extra bag is needed."
        )
        assert (answer - 1) * b < a <= answer * b
    elif kind == "rate":
        a, b, t = r(2, 15), r(2, 23), r(2, 75)
        question = (
            f"{p} can fold {a} paper stars per minute and {q} can fold {b} per minute. "
            f"Starting together, how many minutes do they need to fold {(a+b)*t} stars "
            "at those constant rates?"
        )
        reasoning = (
            f"Together they make {a} + {b} = {a+b} stars per minute. "
            f"Dividing the target by the rate gives {(a+b)*t} / {a+b} = {t} minutes."
        )
        answer = t
        assert a * answer + b * answer == (a + b) * t
    elif kind == "time":
        start = r(330, 900)
        duration, rest = r(45, 365), r(5, 40)
        end = start + duration + rest
        question = (
            f"{p} sets off at {start//60:02}:{start%60:02} and arrives the same day at "
            f"{end//60:02}:{end%60:02}. The only stop lasts {rest} minutes. "
            "How many minutes are spent moving?"
        )
        reasoning = (
            f"The times are {start} and {end} minutes after midnight. "
            f"Elapsed time is {end-start} minutes. Subtract the stop to get "
            f"{end-start} - {rest} = {duration} minutes."
        )
        answer = duration
        assert 60 * (end // 60 - start // 60) + end % 60 - start % 60 - rest == answer
    elif kind == "age":
        a, b, t = r(4, 42), r(2, 23), r(2, 28)
        question = (
            f"{p} is {b} years older than {q}. In {t} years their ages will add up to "
            f"{2*a+b+2*t}. How old is {p} now?"
        )
        reasoning = (
            f"Today their ages add up to {2*a+b+2*t} - 2 × {t} = {2*a+b}. Subtracting "
            f"the age gap gives twice {q}'s age, {2*a}. So {q} is {a} and {p} is {a+b}."
        )
        answer = a + b
        assert answer + answer - b + 2 * t == 2 * a + b + 2 * t
    elif kind == "share":
        a, b, c, n = r(2, 12), r(2, 13), r(2, 18), r(2, 23)
        total = n * (a + b + c)
        question = (
            f"{p}, {q} and {s} share {total} {item} in the ratio {a}:{b}:{c}, respectively. "
            f"How many {item} does {q} get?"
        )
        reasoning = (
            f"There are {a+b+c} parts. Each part is {total} / {a+b+c} = {n}. "
            f"{q} gets {b} parts, or {b} × {n} = {b*n}."
        )
        answer = b * n
        assert (a + b + c) * answer == total * b
    elif kind == "linear":
        a, b, x = r(2, 28), r(1, 75), r(-35, 90)
        var = rng.choice("xyzntk")
        question = f"Solve for {var} in {a}{var} + {b} = {a*x+b}."
        reasoning = (
            f"Subtract {b} from both sides to get {a}{var} = {a*x}. "
            f"Divide by {a} to get {var} = {a*x}/{a} = {x}."
        )
        answer = x
        assert a * answer + b == a * x + b
    elif kind == "series":
        first, diff, n = r(-50, 100), r(2, 19), r(5, 41)
        question = (
            f"An arithmetic sequence begins {first}, {first+diff}, {first+2*diff}. "
            f"What is the term at position {n}, counting the first term as position 1?"
        )
        answer = first + (n - 1) * diff
        reasoning = (
            f"The common difference is {diff}. To reach position {n} take {n-1} steps "
            f"from the first term. That gives {first} + {n-1} × {diff} = {answer}."
        )
        assert list(itertools.islice(itertools.count(first, diff), n))[-1] == answer
    elif kind == "pair":
        a, b, m = r(2, 16), r(2, 16), r(2, 42)
        question = (
            f"A menu has {a} starters, {b} main dishes and {m} desserts. "
            "How many different meals are possible by choosing one from each category?"
        )
        answer = a * b * m
        reasoning = (
            f"Each of the {a} starters can go with {b} main dishes, giving {a*b} pairs. "
            f"Each pair has {m} dessert options. This makes {a*b} × {m} = {answer} meals."
        )
        assert sum([a * b] * m) == answer
    elif kind == "fraction":
        d = r(3, 21)
        num, n, gift = r(1, d - 1), r(4, 80), r(1, 16)
        total = d * n
        question = (
            f"{p} gives {num}/{d} of a collection of {total} {item} to {q}. "
            f"Then {s} gives {p} {gift} new {item}. How many does {p} have now?"
        )
        answer = (d - num) * n + gift
        reasoning = (
            f"The first gift is {total} × {num}/{d} = {n*num}. This leaves "
            f"{total-n*num} of the original {item}. Adding {gift} gives {answer}."
        )
        assert (total + gift - answer) * d == total * num
    elif kind == "median":
        values = rng.sample(range(1, 160), rng.choice((5, 7, 9, 11)))
        ordered = sorted(values)
        mid = len(values) // 2
        question = f"Find the median of the following numbers: {', '.join(map(str, values))}."
        answer = ordered[mid]
        reasoning = (
            f"In increasing order they are {', '.join(map(str, ordered))}. "
            f"With {len(values)} values the middle is at position {mid+1}. Its value is {answer}."
        )
        assert sum(v < answer for v in values) == sum(v > answer for v in values)
    elif kind == "score":
        good, bad, points, loss = r(2, 55), r(2, 24), r(2, 15), r(1, 7)
        question = (
            f"In a quiz a correct response earns {points} points and an incorrect one loses "
            f"{loss}. Starting at zero, {q} answers all {good+bad} questions and gets {good} "
            "right. What is the final score? Negative scores are allowed."
        )
        reasoning = (
            f"There are {good} correct and {bad} incorrect responses. "
            f"The gains are {good*points} points and the penalties are {bad*loss}. "
            f"The score is {good*points} - {bad*loss} = {good*points-bad*loss}."
        )
        answer = good * points - bad * loss
        assert answer == sum([points] * good + [-loss] * bad)
    elif kind == "unit":
        a, b, n = r(2, 48), r(2, 99), r(2, 14)
        question = (
            f"Each of {n} rolls holds {a} meters and {b} centimeters of ribbon. "
            "What is the combined length in centimeters?"
        )
        answer = n * (100 * a + b)
        reasoning = (
            f"One meter is 100 centimeters. One roll is {a} × 100 + {b} = {100*a+b} "
            f"centimeters. All the rolls together give {n} × {100*a+b} = {answer} centimeters."
        )
        assert answer == 100 * (a * n) + b * n
    elif kind == "area":
        a, b, c = r(2, 47), r(2, 55), r(2, 26)
        question = (
            f"A row contains {c} identical triangular flags. Each has a base of {2*a} cm "
            f"and a perpendicular height of {b} cm. What is their total area in square centimeters?"
        )
        answer = a * b * c
        reasoning = (
            f"One triangle covers half its base times its height, or "
            f"{2*a} × {b} / 2 = {a*b} square centimeters. The {c} flags cover {answer} in total."
        )
        assert 2 * answer == (2 * a) * b * c
    elif kind == "choice":
        a, b = r(3, 22), r(3, 35)
        question = (
            f"A club has {a} junior members and {b} senior members. How many committees "
            "have exactly two junior members and one senior member? Order does not matter."
        )
        answer = math.comb(a, 2) * b
        reasoning = (
            f"Choose two juniors in {a} × {a-1}/2 = {a*(a-1)//2} ways. There are {b} "
            f"choices for the senior. The product is {a*(a-1)//2} × {b} = {answer}."
        )
        assert answer == sum(range(a)) * b
    elif kind == "update":
        start, a, b, n = r(15, 140), r(2, 41), r(2, 18), r(2, 16)
        question = (
            f"A counter starts at {start}. In each round {a+b} is added and then {b} is "
            f"subtracted. What number is displayed after {n} complete rounds?"
        )
        answer = start + a * n
        reasoning = (
            f"The change per round is {a+b} - {b} = {a}. Over {n} rounds the increase "
            f"is {a*n}. Add this to the starting number to get {start} + {a*n} = {answer}."
        )
        check = start
        for _ in range(n):
            check += a + b
            check -= b
        assert check == answer
    elif kind == "order":
        a, b, c = r(2, 85), r(2, 29), r(2, 39)
        question = (
            f"{p} has {a} {item}. {q} has {b} more than {p}, and {s} has {c} more "
            f"than {q}. How many {item} do they have altogether?"
        )
        answer = 3 * a + 2 * b + c
        reasoning = (
            f"{q} has {a+b} and {s} has {a+b+c}. Add all three counts to get "
            f"{a} + {a+b} + {a+b+c} = {answer}."
        )
        assert answer == sum((a, a + b, a + b + c))
    elif kind == "three_days":
        a, b, c = r(3, 88), r(2, 8), r(1, 18)
        question = (
            f"{p} collects {a} {item} on Monday. On Tuesday {p} collects {b} times as many "
            f"as on Monday. On Wednesday {p} collects {c} more than on Monday. "
            "How many were collected over the three days?"
        )
        answer = a * (b + 2) + c
        reasoning = (
            f"Tuesday contributes {b} × {a} = {a*b} and Wednesday adds {a} + {c} = {a+c}. "
            f"Across all three days the total is {a} + {a*b} + {a+c} = {answer}."
        )
        assert answer == sum((a, a * b, a + c))
    else:
        raise ValueError(f"unknown exercise {kind}")
    return Example(kind, question, reasoning, answer)


def exercises(seed=SEED):
    """Resample repeated questions. A deterministic infinite stream supplies the token quota."""
    rng = random.Random(seed)
    seen = set()
    while True:
        ex = generate(rng.choice(KINDS), rng)
        if ex.question in seen:
            continue
        seen.add(ex.question)
        yield {"text": ex.format(rng.randrange(4))}
