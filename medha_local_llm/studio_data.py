"""Project-authored text supervision. Never imported by the inference service."""

from __future__ import annotations

# Training paraphrases, Python and JavaScript targets. Inputs have the types
# indicated by the examples. A name slot may be bound after decoding.
PROGRAMS = [
    (
        "remove duplicates from a list|deduplicate an array|keep unique items in order|drop repeated values|filter out duplicates|return distinct elements",
        "def unique(items):\n    return list(dict.fromkeys(items))",
        "function unique(items) {\n  return [...new Set(items)];\n}",
    ),
    (
        "reverse a string|reverse text|flip a word backwards|reverse the characters of a string|invert a text string|spell a word in reverse",
        "def reverse_text(text):\n    return text[::-1]",
        "function reverseText(text) {\n  return Array.from(text).reverse().join('');\n}",
    ),
    (
        "test for a palindrome|check whether a word is a palindrome|detect palindromes|see if a string reads the same backwards|check palindrome text|recognize a palindrome",
        "def is_palindrome(text):\n    return text == text[::-1]",
        "function isPalindrome(text) {\n  return text === Array.from(text).reverse().join('');\n}",
    ),
    (
        "find the greatest common divisor|compute gcd|calculate the gcd of two integers|find the highest common factor|use Euclid's algorithm for gcd|calculate a greatest common divisor",
        "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)",
        "function gcd(a, b) {\n  while (b) [a, b] = [b, a % b];\n  return Math.abs(a);\n}",
    ),
    (
        "count vowels in text|find the number of vowels|count English vowels|total the vowels in a string|count vowel letters|calculate a vowel count",
        "def count_vowels(text):\n    return sum(c in 'aeiou' for c in text.lower())",
        "function countVowels(text) {\n  return (text.match(/[aeiou]/gi) || []).length;\n}",
    ),
    (
        "calculate factorial|find the factorial of a number|compute n factorial|implement the factorial function|factorial using a loop|return a factorial",
        "def factorial(n):\n    if n < 0:\n        raise ValueError('negative input')\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
        "function factorial(n) {\n  if (n < 0) throw new RangeError('negative input');\n  let result = 1;\n  for (let i = 2; i <= n; i++) result *= i;\n  return result;\n}",
    ),
    (
        "calculate an arithmetic mean|return the average|average the values in a list|compute the mean of an array|get the average of numbers|find a mean value",
        "def mean(values):\n    return sum(values) / len(values) if values else None",
        "function mean(values) {\n  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;\n}",
    ),
    (
        "flatten nested lists by one level|flatten an array of arrays|flatten a list of lists|join nested lists into one|unpack a two dimensional array|flatten one level",
        "def flatten(rows):\n    return [item for row in rows for item in row]",
        "function flatten(rows) {\n  return rows.flat(1);\n}",
    ),
    (
        "compute fibonacci numbers|return the nth fibonacci number|calculate a fibonacci term|find fibonacci iteratively|implement the fibonacci sequence|give the fibonacci value at n",
        "def fibonacci(n):\n    if n < 0:\n        raise ValueError('negative input')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        "function fibonacci(n) {\n  if (n < 0) throw new RangeError('negative input');\n  let a = 0, b = 1;\n  for (let i = 0; i < n; i++) [a, b] = [b, a + b];\n  return a;\n}",
    ),
    (
        "sum the squares of numbers|add up squared values|find the sum of squares|total the squared elements|calculate sum of squares|sum each value squared",
        "def sum_squares(values):\n    return sum(x * x for x in values)",
        "function sumSquares(values) {\n  return values.reduce((sum, x) => sum + x * x, 0);\n}",
    ),
    (
        "test if an integer is prime|check primality|determine whether a number is prime|detect prime numbers|implement a prime number test|check for a prime",
        "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
        "function isPrime(n) {\n  if (n < 2) return false;\n  for (let i = 2; i * i <= n; i++) {\n    if (n % i === 0) return false;\n  }\n  return true;\n}",
    ),
    (
        "perform binary search on a sorted array|implement binary search|look up an index using binary search|find a target in a sorted list|search a sorted array by halving|binary search for an item",
        "def binary_search(xs, target):\n    lo, hi = 0, len(xs)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo if lo < len(xs) and xs[lo] == target else -1",
        "function binarySearch(xs, target) {\n  let lo = 0, hi = xs.length;\n  while (lo < hi) {\n    const mid = Math.floor((lo + hi) / 2);\n    if (xs[mid] < target) lo = mid + 1;\n    else hi = mid;\n  }\n  return lo < xs.length && xs[lo] === target ? lo : -1;\n}",
    ),
]

# Initial response and a context-dependent follow-up. Study notes can be
# exported using the same decoder as the conversational path.
DIALOGUES = [
    (
        "I am nervous about my interview|I have a job interview tomorrow|interview anxiety is getting to me|help me prepare for an interview|I am scared of the interview|interviews make me anxious",
        "An interview can feel like a lot of pressure. What part worries you most, introducing yourself or answering questions?",
        "Try a short practice round. Tell me about a time you solved a problem, what you did and how it turned out.",
    ),
    (
        "I am overwhelmed with work|I have too much to do|I feel overwhelmed and stuck|my workload is overwhelming|everything feels like too much|I am swamped with tasks",
        "That sounds exhausting. Let's make the next few minutes easier. Which task has the nearest deadline?",
        "Write down one action you can finish in ten minutes. Put the other tasks aside until that timer ends.",
    ),
    (
        "I passed my exam|I finally graduated|I got the job|I got promoted today|I won a competition|I got great news",
        "Congratulations! What part of that achievement are you most proud of?",
        "Take a moment to celebrate. If someone helped you along the way, telling them the news can be a nice way to share it.",
    ),
    (
        "I feel lonely today|I miss my friends|I am feeling alone|I feel left out|I wish I had someone to talk to|I am lonely",
        "I'm sorry you're feeling alone. Would you like to tell me what today has been like?",
        "We can keep talking here. If someone comes to mind, a short message asking how they've been can also make it easier to reconnect.",
    ),
    (
        "I messed up today|I failed an exam|I made a big mistake|I am disappointed in myself|I failed my test|I feel like a failure",
        "That sounds painful. One setback doesn't define you. Do you want to talk about what happened or think through a next step?",
        "Separate what happened from what you can change. Pick one thing to practice before your next attempt.",
    ),
    (
        "I am struggling to focus|I keep getting distracted|I cannot concentrate|I keep procrastinating|I have trouble focusing|I need help focusing",
        "What are you trying to focus on? We can break it into a small first step.",
        "Try closing the other tabs and setting a five-minute timer. Start with just one paragraph or one problem.",
    ),
    (
        "I want to learn Python|help me learn Python|teach me Python basics|where do I start with Python|I am new to Python programming|I want to start learning Python",
        "Start with a tiny program that does something useful. Try print(3 * 4), then replace the numbers with variables. Have you run Python before?",
        "Try price = 12 and count = 3 on separate lines. Add print(price * count). Change count and predict the result before running it.",
    ),
    (
        "I need a study plan|help me prepare for exams|how can I study better|make a revision schedule|I need a revision plan|I want to plan my study time",
        "How many days do you have before the exam, and which topic feels hardest?",
        "Try a 25-minute block. Spend ten minutes recalling the topic from memory, ten on practice questions and five checking mistakes.",
    ),
    (
        "I am stuck debugging|help me debug my program|my code keeps crashing|my program has a bug|I cannot fix this error|I need help debugging code",
        "What did you expect the program to do, and what happened instead? Share the smallest example you can, with any secrets removed.",
        "Start with the last line of the error. Find the first line in your own code mentioned above it, then check the values on that line.",
    ),
    (
        "binary search|binary search algorithm|how binary search works|searching a sorted list|binary search basics|binary search explained",
        "Binary search finds a target in sorted data. Compare the middle value with the target. Keep the half that can still contain it and repeat until you find it or the interval is empty. Each step roughly halves the search space, so the time grows as O(log n).",
        "Look for 8 in [2, 4, 6, 8, 10]. The middle value is 6. Since 8 is larger, search [8, 10]. The first value is the target.",
    ),
    (
        "gradient descent|gradient descent optimization|how gradient descent works|gradient descent basics|gradient descent in machine learning|the gradient descent algorithm",
        "Gradient descent reduces a loss by changing parameters in the direction opposite to the gradient. The learning rate controls the size of each update. A very large step can overshoot the minimum.",
        "For the loss x squared, the gradient is 2x. At x = 3 with learning rate 0.1, the next value is 3 - 0.1 * 6 = 2.4. The loss falls from 9 to 5.76.",
    ),
    (
        "photosynthesis|how plants make food|plant photosynthesis|how photosynthesis works|photosynthesis basics|the process of photosynthesis",
        "Plants use light energy to turn water and carbon dioxide into sugars, releasing oxygen. Chlorophyll helps capture light. The sugars provide energy and material for growth.",
        "Imagine two similar plants with the same water and soil. The one receiving less light may produce less sugar, slowing its growth.",
    ),
    (
        "transformers in AI|transformer neural networks|how transformers work|the transformer architecture|transformers in machine learning|attention in transformers",
        "A Transformer represents text as tokens. Attention lets each token combine information from other tokens. In a language model, a causal mask prevents it from reading future tokens while predicting the next one.",
        "In 'the cat drank because it was thirsty', attention can help connect 'it' to 'cat'. Different attention heads can learn different relationships.",
    ),
    (
        "Ohm's law|electrical resistance and voltage|the relationship between current and resistance|voltage current and resistance|Ohms law|how Ohm's law works",
        "For an ohmic component at a constant temperature, voltage equals current times resistance. Use volts for voltage, amperes for current and ohms for resistance.",
        "A 6 ohm resistor carrying 2 amperes has a voltage drop of 12 volts. Its power dissipation is 24 watts, so its power rating matters.",
    ),
    (
        "the water cycle|evaporation and condensation|how the water cycle works|water cycle basics|the hydrological cycle|the stages of the water cycle",
        "Water evaporates from surfaces and plants release water vapor. Cooling vapor condenses into droplets. Rain or snow returns water to the surface, where it can flow into streams or soak into the ground.",
        "A puddle shrinks in sunshine as water evaporates. When humid air cools high above the ground, droplets can form a cloud.",
    ),
]

PICTURES = [
    "mountains|mountain lake|mountain range|alpine peaks|rocky mountains|mountain peaks|mountain landscape|alpine lake",
    "desert|sand dunes|a sandy desert|desert hills|dunes|desert landscape|rolling dunes|desert sands",
    "sea|ocean|the coast|seaside cliffs|a seascape|ocean cliffs|coastal landscape|seascape",
]
