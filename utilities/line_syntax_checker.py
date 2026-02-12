from lark import Lark, exceptions
## from lark.lexer import Token #?

python_line_grammar = r"""
    start: stmt

    stmt: assign
        | if_stmt
        | loop_stmt
        | try_stmt
        | simple_stmt
        | expr
        | import_stmt
        | def_stmt
        | from_stmt

    // -------------------------------------------------------
    // Keyword "rest of line" compatible statements
    // -------------------------------------------------------

    import_stmt: "import" (WS REST_OF_LINE)?
    def_stmt:    "def"    (WS REST_OF_LINE)?
    from_stmt:   "from"   (WS REST_OF_LINE)?

    // REST_OF_LINE must match 1+ chars (Earley forbids zero-width terminals)
    REST_OF_LINE: /[^\n]+/

    // -------------------------------------------------------
    // Assignment & expression statements
    // -------------------------------------------------------
    assign: NAME "=" expr                    -> assign

    if_stmt: IF expr ":"                     -> if_stmt
           | ELIF expr ":"                   -> elif_stmt
           | ELSE ":"                        -> else_stmt

    loop_stmt: FOR NAME "in" expr ":"        -> for_stmt
             | WHILE expr ":"                -> while_stmt

    try_stmt: TRY ":"                        -> try_stmt
             | EXCEPT [NAME] ":"             -> except_stmt
             | FINALLY ":"                   -> finally_stmt

    simple_stmt: RETURN [expr]               -> return_stmt
               | PASS                        -> pass_stmt
               | BREAK                       -> break_stmt
               | CONTINUE                    -> continue_stmt

    // -------------------------------------------------------
    // Expressions
    // -------------------------------------------------------

    ?expr: comparison
    ?comparison: arith_expr (comp_op arith_expr)*
    comp_op: "==" | "!=" | "<" | "<=" | ">" | ">="

    ?arith_expr: term (("+"|"-") term)*
    ?term: factor (("*"|"/"|"//"|"%") factor)*
    ?factor: ("+"|"-"|"not") factor
           | power
    ?power: atom ("**" factor)?
    ?atom: NAME
         | NUMBER
         | STRING
         | NAME "(" [args] ")" -> func_call
         | "(" expr ")"

    args: expr ("," expr)*

    // -------------------------------------------------------
    // Keywords
    // -------------------------------------------------------
    DEF: "def"
    IF: "if"
    ELIF: "elif"
    ELSE: "else"
    FOR: "for"
    WHILE: "while"
    TRY: "try"
    EXCEPT: "except"
    FINALLY: "finally"
    RETURN: "return"
    PASS: "pass"
    BREAK: "break"
    CONTINUE: "continue"

    // -------------------------------------------------------
    // Lexical tokens
    // -------------------------------------------------------

    NAME: /(?!def$|if$|elif$|else$|for$|while$|try$|except$|finally$|return$|pass$|break$|continue$)[a-zA-Z_][a-zA-Z0-9_]*/
    NUMBER: /\d+(\.\d+)?/
    STRING: /"[^"]*"|'[^']*'/

    %import common.WS
    %ignore WS
"""



# Initialize parser
parser = Lark(python_line_grammar, start="start", parser="earley")

def is_syntax_correct(line: str) -> bool:
    """
    Check if a single line of Python code is syntactically correct 
    or falls back to the 'junk' rule.
    """
    stripped = line.strip()
    if not stripped:
        return True # empty line is considered correct

    try:
        tree = parser.parse(stripped)
        return True
        
    except exceptions.LarkError:

        return False

if __name__ == "__main__":
    test_code = """
x = 5
def foo():
if x > 0:
some_random_expression(1, 2, 3)

if x
elif y == 2
def foo(x, y)
try

]
[
}
!@#$
"""
lines = test_code.strip().splitlines()
print("--- Syntax Check Results ---")

for i, line in enumerate(lines, start=1):
    result = is_syntax_correct(line)
    print(f"Line {i}: '{line}' -> {'✅ correct' if result else '❌ incorrect'}")