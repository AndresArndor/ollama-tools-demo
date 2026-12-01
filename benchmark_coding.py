"""Short, deterministic coding fixtures. Model answers are graded as text."""
import re

# Each language has two output predictions and two constrained writing tasks.
CODING = (
    ('bash-quoted-array', 'Bash', 'read',
     'What does this Bash script print, excluding the final newline?\n'
     '```bash\na=("a b" c)\nprintf "%s|%s\\n" "${a[0]}" "${#a[@]}"\n```', ('a b|2',)),
    ('bash-pipeline-status', 'Bash', 'read',
     'What does this Bash script print, excluding the final newline?\n'
     '```bash\nset -o pipefail\n(exit 7) | (exit 3) | true\nprintf "%s\\n" "$?"\n```', ('3',)),
    ('bash-default', 'Bash', 'write',
     'Write one double-quoted Bash word using parameter expansion. Use variable name port and '
     'produce 8080 if port is unset or empty, without assigning to port.',
     ('"${port:-8080}"',)),
    ('bash-array-length', 'Bash', 'write',
     'Write one double-quoted Bash word using parameter expansion that yields the number of '
     'elements in the indexed array items.', ('"${#items[@]}"', '"${#items[*]}"')),
    ('ruby-array-alias', 'Ruby', 'read',
     'What does this Ruby script print, excluding the final newline?\n'
     '```ruby\na = [1, 2]\nb = a\na += [3]\nb << 4\nputs a.sum - b.sum\n```', ('-1',)),
    ('ruby-integer-division', 'Ruby', 'read',
     'What does this Ruby script print, excluding the final newline?\n'
     '```ruby\nputs [(-7).div(3), -7 % 3].join(",")\n```', ('-3,2',)),
    ('ruby-map-length', 'Ruby', 'write',
     'Given a Ruby array words of strings, write one expression using map and a symbol-to-proc '
     'argument to return an array of their lengths.',
     ('words.map(&:length)', 'words.map(&:size)')),
    ('ruby-hash-default', 'Ruby', 'write',
     'Write one Ruby expression using fetch to read key :count from the hash stats, returning '
     '0 when the key is absent.', ('stats.fetch(:count, 0)', 'stats.fetch(:count) { 0 }')),
    ('c-short-circuit', 'C', 'read',
     'What does this C snippet print inside main, with stdio.h included?\n'
     '```c\nint n = 0;\nint ok = n && ++n;\nprintf("%d,%d", n, ok);\n```', ('0,0',)),
    ('c-static-local', 'C', 'read',
     'What does this C program print?\n'
     '```c\n#include <stdio.h>\nint next(void) { static int n = 1; return n *= 2; }\n'
     'int main(void) { int a = next(); int b = next(); printf("%d,%d", a, b); }\n```', ('2,4',)),
    ('c-low-bit', 'C', 'write',
     'Given an unsigned int n, write one C expression using bitwise AND to obtain its lowest '
     'bit as 0 or 1. Use decimal literal 1 with or without an unsigned suffix.',
     ('n & 1', '1 & n', 'n & 1u', '1u & n', 'n & 1U', '1U & n')),
    ('c-array-count', 'C', 'write',
     'In the same scope as the C declaration int a[6], write one expression using sizeof twice '
     'and division to find the element count. Refer to the whole array and its first element.',
     ('sizeof a / sizeof a[0]', 'sizeof(a) / sizeof(a[0])',
      'sizeof(a) / sizeof a[0]', 'sizeof a / sizeof(a[0])',
      'sizeof a / sizeof *a', 'sizeof(a) / sizeof(*a)',
      'sizeof(a) / sizeof *a', 'sizeof a / sizeof(*a)')),
    ('cpp-value-vs-reference', 'C++', 'read',
     'What does this C++ snippet print inside main, with iostream included?\n'
     '```cpp\nint n = 2;\nauto copy = n;\nauto& ref = n;\ncopy += 3;\nref *= 4;\n'
     'std::cout << copy << "," << n;\n```', ('5,8',)),
    ('cpp-lambda-capture', 'C++', 'read',
     'What does this C++ snippet print inside main, with iostream included?\n'
     '```cpp\nint n = 2;\nauto f = [n] { return n + 1; };\n'
     'n = 9;\nstd::cout << f() << "," << n;\n```', ('3,9',)),
    ('cpp-sort-descending', 'C++', 'write',
     'Given std::vector<int> values and all necessary headers, write one C++ statement using '
     'std::sort with reverse iterators to sort values descending in place.',
     ('std::sort(values.rbegin(), values.rend());',
      'std::sort(std::rbegin(values), std::rend(values));')),
    ('cpp-clamp', 'C++', 'write',
     'Given int x and the algorithm header, write one C++17 expression using std::clamp to '
     'bound x between 0 and 100 inclusive.', ('std::clamp(x, 0, 100)', 'std::clamp<int>(x, 0, 100)')),
    ('csharp-null-coalescing', 'C#', 'read',
     'What does this C# snippet print in a context where System is imported?\n'
     '```csharp\nint? x = 0;\nint? y = null;\nConsole.Write((x ?? 9) + (y ?? 4));\n```', ('4',)),
    ('csharp-captured-variable', 'C#', 'read',
     'What does this C# snippet print in a context where System is imported?\n'
     '```csharp\nint x = 3;\nFunc<int> f = () => x * 2;\nx++;\nConsole.Write(f());\n```', ('8',)),
    ('csharp-safe-length', 'C#', 'write',
     'Given a nullable C# string s, write one expression using null-conditional and '
     'null-coalescing operators to get its length or -1 if it is null.',
     ('s?.Length ?? -1', '(s?.Length) ?? -1')),
    ('csharp-linq-even', 'C#', 'write',
     'Given int[] nums and System.Linq imported, write one C# expression using the Where '
     'extension method and a lambda with parameter n to select the even integers. Return '
     'the filtered enumerable directly.', ('nums.Where(n => n % 2 == 0)',
                                           'nums.Where((n) => n % 2 == 0)')),
    ('python-aliased-rows', 'Python', 'read',
     'What does this Python 3 code print, excluding the final newline?\n'
     '```python\na = [[0]] * 3\na[0].append(4)\nprint(sum(len(row) for row in a))\n```', ('6',)),
    ('python-slice-copy', 'Python', 'read',
     'What does this Python 3 code print, excluding the final newline?\n'
     '```python\na = [1, 2, 3, 4]\nb = a[::-2]\na[-1] = 9\nprint(sum(b))\n```', ('6',)),
    ('python-odd-squares', 'Python', 'write',
     'Given a Python list xs of integers, write one list comprehension with loop variable n '
     'that returns the squares of the odd values in their original order.',
     ('[n ** 2 for n in xs if n % 2]', '[n * n for n in xs if n % 2]',
      '[n ** 2 for n in xs if n % 2 == 1]', '[n * n for n in xs if n % 2 == 1]',
      '[n ** 2 for n in xs if n % 2 != 0]', '[n * n for n in xs if n % 2 != 0]')),
    ('python-dict-default', 'Python', 'write',
     'Given a Python dictionary counts, write one expression using get to read the string '
     'key cats and return 0 if the key is missing.', ('counts.get("cats", 0)', "counts.get('cats', 0)")),
    ('go-slice-alias', 'Go', 'read',
     'What does this Go snippet print inside main, with fmt imported?\n'
     '```go\na := []int{1, 2, 3}\nb := a[1:]\nb[0] = 7\nfmt.Printf("%d,%d", a[1], len(b))\n```', ('7,2',)),
    ('go-defer-value', 'Go', 'read',
     'What does this Go snippet print inside main, with fmt imported?\n'
     '```go\nx := 1\ndefer fmt.Print(x)\nx = 2\ndefer fmt.Print(x)\n```', ('21',)),
    ('go-reslice', 'Go', 'write',
     'Given a Go slice items with at least two elements, write one expression using simple '
     'slice syntax (one colon) to select exactly its first two elements.', ('items[:2]', 'items[0:2]')),
    ('go-copy', 'Go', 'write',
     'Given a Go []int named src, write one expression using append with an empty []int '
     'to make an independent copy of its elements. The result may be nil for an empty input.',
     ('append([]int{}, src...)', 'append([]int(nil), src...)')),
    ('brainfuck-transfer', 'Brainfuck', 'read',
     'All Brainfuck cells start at zero, with the pointer at cell 0. After this program, what '
     'is the decimal value of cell 1?\n```text\n+++[>++<-]>+\n```', ('7',)),
    ('brainfuck-nested', 'Brainfuck', 'read',
     'All Brainfuck cells start at zero, with the pointer at cell 0. After this program, what '
     'decimal byte does the final dot output?\n'
     '```text\n++[>+++[>++<-]<-]>>.\n```', ('12',)),
    ('brainfuck-add-move', 'Brainfuck', 'write',
     'Write a Brainfuck fragment using exactly five commands. Start at cell 0 with both '
     'cells zero. Add 2 to cell 0 and 2 to cell 1, ending at cell 1. Use no loops.',
     ('++>++',)),
    ('brainfuck-zero-cell', 'Brainfuck', 'write',
     'Write a three-command Brainfuck loop that clears the current cell by decrementing '
     'it until zero, without moving the pointer.', ('[-]',)),
)

# Preserve quoted literals and compound operators when comparing whitespace.
TOKENS = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|\w+|\.\.\.|\*\*|::|\?\.|\?\?|=>|==|!=|\S""")


def coding_matches(language, task, answer, references):
    if task == 'read':
        return answer.rstrip('\r\n') in references
    answer = answer.strip()
    if language == 'Brainfuck':
        return re.sub(r'\s+', '', answer) in references
    if language == 'Bash':
        return answer in references
    if '\n' in answer or '\r' in answer:
        return False
    tokens = TOKENS.findall(answer)
    return any(tokens == TOKENS.findall(reference) for reference in references)
