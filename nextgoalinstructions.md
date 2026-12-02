
• AVX2 (256-bit SIMD, 32 Bytes/cycle, ~3.5–4.5 GHz core): ~800M to 1.20B tokens/sec 
• AVX-512 (512-bit SIMD, 64 Bytes/cycle, ~5.0+ GHz core): ~1.67B to 2.50B tokens/sec
• NVIDIA H100 SXM (3.35 TB/s): 418.75B tokens/sec
• NVIDIA H200 SXM (4.80 TB/s): 600.00B tokens/sec
• AMD MI300X (5.30 TB/s): 662.50B tokens/sec
• NVIDIA B200 (8.00 TB/s): 1,000.00B tokens/sec
TARGETS :


• AVX2 (256-bit SIMD, 32 Bytes/cycle, ~3.5–4.5 GHz core): ~800M to 1.20B tokens/sec 
• AVX-512 (512-bit SIMD, 64 Bytes/cycle, ~5.0+ GHz core): ~1.67B to 2.50B tokens/sec
• NVIDIA H100 SXM (3.35 TB/s): 418.75B tokens/sec
• NVIDIA H200 SXM (4.80 TB/s): 600.00B tokens/sec
• AMD MI300X (5.30 TB/s): 662.50B tokens/sec
• NVIDIA B200 (8.00 TB/s): 1,000.00B tokens/sec


---

TASKS :


So see my main goal with this and the thing we have to do right now is to develop crayon and before leveling up before leveling up you must you need to remove all the bloated things and all the things I mean all the bloated things you should remove first and see the coderules.md / CODERULES.md And you must abide by the rules and the thing is that like fully remove all the blood according to if you have if you think there are any bloods then first remove that that is the first job. Second task from here the the main tasks start okay. I don't I don't mean that the previous task was not up to the mark not it was also important very much important task you are an engineer you knew it. So this so the second main task is that and do it very much carefully right now you will see like there are two vocabularies like you know light standard etc etc are there. I want you to remove all the such vocabularies which are built by us and fully do it vendor in replacement okay. Like you know there are and make it and another thing is that like you know and like you can you must do web search like you know modern tokenizers they are making they are making it drop in replacement like the vocabulary the users or enterprise the company the startup whoever it is they can simply drop in their vocabulary from their target model they will just drop in their vocabulary and you will just provide the tokenizer mechanism right you can do web search right so yeah so that is the main task and remove all our side made vocabulary and connection from the demo code from the usage code and that is don't forget that that is very important okay. You should have a macro vision as well as the micro vision for the code and macro vision for the full system. So yeah do that make it full user bring in replacement and remove all the code all the code files which are which were related to our code files for handling our own vocabulary since now we have we don't manage our own vocabulary the users bring in their vocabulary so make that system and remove all the non needy parts that is the second part. Third part is that you should first I mean first acknowledge and get the first two tasks from the third task is the main task is a very much hyper hyper focus is required here okay. And the the thing is that you must continuously evolve until you hit the above given limits far beyond and that is a must have qualification and you must get it anyways and it is your last task not last actually it is your second last task to hit all the goals continuously until and unless you achieve you must hit the goals you must you must try and try and try do not give up and get the goals beyond far beyond the limits I need architectural innovation do whatever but I want the goals to be achieved okay you got it and the last thing but not the least and it is also a main thing that make sure the the working code the the code the user will type or the company or startup whoever it is who will type Who whoever will type must make sure they can bring in the vocabulary or whatever you are, I mean the vocabulary, and they can get the tokenizers, uh, get within, I mean, that get the full tokenization ready, uh, like it basically the setup code, the demo code, the set up basically for the developer side code, the developer who writes the code to integrate it on or use it on the tokenization basically side of part, it should be, uh, like some very much like the maximum five, uh, five lines maximum for that, do not expect five lines and, uh, I'll say to make it within three or four lines, but maximum five lines is Okay, guys. Okay, I guess five lines is fine for the limit. And the last task, really the last task, make it sglang or VLLM or such libraries compatible so the big libraries and anyone from the take world, anyone from the take world, and integrate is integrable, the cryon should be integrable into those seamlessly.Purge Dead Weight: Delete unused wrappers, redundant abstraction layers, legacy CLI scripts, bloated logging/telemetry hooks, and any third-party runtime dependencies that sit in the hot main path.
Strict Rule Alignment: Once you share CODERULES.md, every file modification will strictly enforce your naming, memory-safety, compiler-flag, and modularity constraints.
this is must 

BYOV (Bring-Your-Own-Vocabulary) Drop-In Architecture
Modern high-throughput tokenizers (tiktoken, tokenizers, SentencePiece, Kitoken) decouple the vocabulary artifact from the execution engine. CRAYON will no longer ship or maintain internal vocabularies (light, standard, etc.).
Delete Internal Vocab Artifacts & Loaders:

Drop-In Compatibility with vLLM & SGLang
Both vLLM (vllm/transformers_utils/tokenizer.py) and SGLang (sglang/srt/hf_transformers_utils.py) expect tokenizers to conform to the Hugging Face PreTrainedTokenizerFast / TokenizerBase duck-typed protocol.
To make CRAYON seamlessly integrable into vLLM, SGLang, and Hugging Face pipelines:

And the most best important thing you must not forget ever, do not write code or cross code first, check each and every line of code before you do anything and do not trust any code blindly, do not trust blindly, you must analyze the logic behind it and do not inflate any score, that's a thing, do not inflate, do not lie and always be honest on the score and on the target thing, keep on trying until you currently it happens, just keep on trying, be optimistic and keep on trying, but no lying, no, no such shits

CODE RULES
Untested code is rejected. No discussion. No exceptions. If it wasn’t run and verified, it does not enter the codebase.

You are fully responsible for every line you submit. AI-generated code is treated as your own work. “The model wrote it” is not an argument. If you cannot explain every line, do not submit it.

Any presence of //TODO, placeholders, unfinished logic, or hard-coded values that belong in config will result in immediate rejection. No warnings.

Code generated by Google models is treated as low-signal by default and faces higher scrutiny. Prefer stronger models or write it yourself. Slop is still slop regardless of the source.

Solve the problem with the absolute minimum number of lines and moving parts. Extra complexity is a defect. If a simpler solution exists, the current one is wrong.

Comments are restricted. Only non-obvious intent is allowed. Explanatory comments that restate the code will be deleted. Prefer self-documenting code.

Clarity is non-negotiable. Clever, dense, or “optimized” code that reduces readability is rejected. Complexity that cannot be justified is failure.

These rules are absolute. Violations are rejected without soft feedback or negotiation. Fix the code or do not submit.


---

## MANDATORY BENCHMARK BAR (REAL-WORLD HARDEST BENCHMARK)
- Do NOT use a tiny repeating 480-byte paragraph or `tok0..tok49571` synthetic filler in `bench_turbo.py`.
- Benchmark on a **real-world, hardest-case diverse corpus** (mixed English/technical prose, Python/C++ source code, JSON/structured logs, numbers, punctuation, and Unicode/emoji with thousands of unique words so the word cache experiences realistic misses—NO artificial 100% L1 cache-hit loops).
- Test with a **real external BYOV vocabulary** (e.g., real 50k–128k BPE `tokenizer.json` / `.tiktoken` downloaded or built from real subword merges, never dummy `tokN` placeholders).
- Report **both** diverse/cold-cache `tokens/sec` & `MB/s` and batch `tokens/sec` honestly, and optimize the real-world trie-walk & cache-miss hot path to push real-world throughput as high as physically possible.
