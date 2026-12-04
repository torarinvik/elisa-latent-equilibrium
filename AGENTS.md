# Repository instructions

- Keep every source file at or below 600 lines. Split larger files by responsibility.
- Organize code into subfolder whenever a folder contains more than 20 files
- Regularly clean up repo to make it look as professional as possible
- Make sure documentation is up to date at all time
- Do not commit temporary scripts or temporary documentation.
- All documentation should strive to be as easy to understand as possible for people that are unfamiliar with the codebase and domain

* Use expression based style that can be enforced by the compiler such as loop expressions and block expressions, first consider comprehensions like array comprehensions, when they aren't flexible enough use expression based loops for both while loops and for loops, if none of them makes sense a loop that returns void is fine, but you should have a good reason to do so
* An expression based loop declares its accumulator in its header and yields it, instead of a mutable local declared before the loop and returned after it; a fixed array starts as `[]`, zero-filled ```elisa

    for each in 0..<COUNT |values: mutable f32[COUNT] = []| -> values:

    ​	values[each] <- source[each] * 2.0 ´´´elisa
* Use modules including submodules with good public/private hygiene, do not allow code to live outside modules unless you have a good reason

* Make sure functions are reasonably sized and no larger than necessary
* Keep total amount of struct fields less than 20, split up and prefer composition when more is needed, ideally keep structs to 10 or less, however if performance and data layouts benefits from larger structs, sensible use of tuples  or struct composition is a good idea.
* Avoid abbreviations, use explicit names eg. instead of mat_expr use matrix_expression.
* Make all code as readable as possible, the code should be easy for people to understand that have no knowledge of the codebase or what the code does
* Use refinement types and dafny style contracts on all code unless they obviously have no use for it.
* Prefer reusable refinement types rather than anonymous refinement types unless they are only to be used once
* Use # for single line comments and """ for multi line comments
* * Prefer zero overhead threading of mutable datatypes instead of of mutable references ´´´elisa
  
    def foo(an_array: mutable darray[u8]) ->  darray[u8]: ...
  
    foobar:  mutable darray[u8] = ...
  
    foobar <- foo(foobar)
  
    ´´´elisa
  
* Use block assignments to encapsulate data at ALL times, unless it is absolutely unreasonable

* Use the -Wnever-leak=strict compiler flag with block assignments. Instead of wrapping code in region blocks when it evaluates to void, use a wildcard assignment. Region blocks are used only when needed for ownership reasons. ```elisa

  _ =

  ​	foo = 25

  ​	print(foo) ´´´elisa

* Use implicit return for last expressions in functions

* Always use views rather than pointers unless you have a valid reason to use pointers instead

* Use Elisa's typestate feature whenever it can help to increase correctness.

* Consider carefully whether variables or fields should be individual, tuples, or structs.

* Use enums, const modules and algebraic data types with payloads to make the code safer, more organized and easier to reason about as long as it's zero overhead and doesn't decrease performance.

* If you find yourself using ad-hoc methods or workarounds, implement a new language feature into the Elisa compiler.

* Never "work around" a compiler bug, always fix the Elisa compiler first.

* Never create a function in order to avoid creating a block assignment.

* Whenever the Elisa standard library is lacking features, extend it
