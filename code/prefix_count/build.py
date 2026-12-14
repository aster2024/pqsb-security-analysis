"""Unified compiler for all prefix_count C++ verification targets.

Depends only on files inside code/ and code/prefix_count/.
"""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CODE = HERE.parent

TARGETS = (
    "prepare",
    "pairs",
    "cover",
    "check_blocks",
    "listed",
    "cap",
    "full",
    "sweep",
    "audit",
    "fiber",
    "core_brute",
    "counterexample",
    "all",
)


def edit_once(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"expected unique match for: {old!r}"
    return src.replace(old, new)


def build_one(name: str, out_path: Path) -> None:
    assert name != "all" and name in TARGETS, f"unknown target {name}"
    base_flags = ["-std=c++17", "-march=native", "-O3", "-Wformat=2"]
    inc_flags = [f"-I{HERE}", f"-I{CODE}"]

    if name in ("check_blocks", "listed", "core_brute"):
        subprocess.run(
            ["g++", *base_flags, str(HERE / f"{name}.cpp"), "-o", str(out_path)],
            check=True,
        )
        return
    if name == "cap":
        subprocess.run(
            ["g++", *base_flags, "-DEXTRA", str(HERE / "listed.cpp"), "-o", str(out_path)],
            check=True,
        )
        return
    if name in ("prepare", "counterexample"):
        subprocess.run(
            ["g++", *base_flags, "-fopenmp", *inc_flags, str(HERE / f"{name}.cpp"), "-o", str(out_path)],
            check=True,
        )
        return

    s = (CODE / "count_cert.cpp").read_text().split("int main(")[0]
    prep_body = (HERE / "prepare.cpp").read_text().split("#undef main\n")[1].split("#ifndef SKIP_MAIN")[0]

    if name in ("pairs", "cover"):
        s = edit_once(s, "struct System {", '#include "memo.inc"\nstruct System {')
        s = edit_once(
            s,
            "    I solve(int r,const Policy pol){",
            "    I solve(int r,const Policy pol){\n        return step(r,pol,true);\n    }\n"
            "    I step(int r,const Policy pol,bool allow){",
        )
        s = edit_once(
            s,
            "            if(mode==2){",
            """            Memo memo{};
            if(allow && r<=2){
                I n;if(!cachep)cachep=new Cache;
                if(memo.query(x,m,r,n))return n;
            }
            if(memo.p)return memo.save(finish(r,pol,mode,row,pm,nm));
            return finish(r,pol,mode,row,pm,nm);
        }
    }
    I finish(int r,const Policy pol,int mode,int row,int pm,int nm){
            int cap=x[0][RHS];
            if(mode==2){""",
        )
        s = edit_once(
            s,
            "if(extra_pivot(r,row,pm,pol.shift))continue;",
            "if(extra_pivot(r,row,pm,pol.shift))return solve(r,pol);",
        )
        s = edit_once(
            s,
            "return plus_count(left,solve(r,pol));\n        }",
            "return plus_count(left,solve(r,pol));",
        )
        s = edit_once(
            s,
            "                    System a=*this;",
            "                    System a;\n                    a.m=m;for(int k=0;k<=r;k++)a.x[k]=x[k];",
        )
        s = edit_once(
            s,
            "            System a=*this;",
            "            System a;\n            a.m=m;for(int k=0;k<=r;k++)a.x[k]=x[k];",
        )
        if name == "cover":
            s = edit_once(s, "Vec x[7];", "Vec x[40];")
            s = edit_once(
                s,
                "int odd[7],cover=0,support[6],rhs[6]",
                "int odd[40],cover=0,support[40],rhs[40]",
            )
        target_body = (HERE / f"{name}.cpp").read_text().split('#include "prepare.cpp"\n')[1]
        full_src = s + "\n" + prep_body + "\n" + target_body
    else:
        assert name in ("full", "sweep", "audit", "fiber")
        s = edit_once(s, "Vec x[7];", "Vec x[40];")
        s = edit_once(
            s,
            "int odd[7],cover=0,support[6],rhs[6]",
            "int odd[40],cover=0,support[40],rhs[40]",
        )
        s = edit_once(
            s,
            "System a=*this;\n                    ans=",
            "System a; a.m=m; for(int k=0;k<=r;k++)a.x[k]=x[k];\n                    ans=",
        )
        s = edit_once(
            s,
            "System a=*this;\n            for(int k=0;k<=r;k++)",
            "System a; a.m=m; for(int k=0;k<=r;k++)a.x[k]=x[k];\n            for(int k=0;k<=r;k++)",
        )
        s += "\n" + prep_body + '\n#include "prefix_exact.hpp"\n'
        if name == "fiber":
            s = edit_once(s, "next_permutation(p,p+11)", "next_permutation(p,p+10)")
            s = edit_once(
                s,
                "\n    System t{};t.m=ALL;t.x[0]=-maskv(ALL);t.x[0][RHS]=cap;",
                "\n    System t{};t.m=1023;t.x[0]=-maskv(1023);t.x[0][RHS]=cap;",
            )
        if name in ("sweep", "fiber"):
            s = edit_once(s, "struct System {", '#include "memo.inc"\nstruct System {')
            s = edit_once(
                s,
                "            if(mode==2){",
                """            Memo memo{};
            if(r<=2){
                I n;if(!cachep)cachep=new Cache;
                if(memo.query(x,m,r,n))return n;
            }
            if(memo.p)return memo.save(finish(r,pol,mode,row,pm,nm));
            return finish(r,pol,mode,row,pm,nm);
        }
    }
    I finish(int r,const Policy pol,int mode,int row,int pm,int nm){
            int cap=x[0][RHS];
            if(mode==2){""",
            )
            s = edit_once(
                s,
                "if(extra_pivot(r,row,pm,pol.shift))continue;",
                "if(extra_pivot(r,row,pm,pol.shift))return solve(r,pol);",
            )
            s = edit_once(
                s,
                "return plus_count(left,solve(r,pol));\n        }",
                "return plus_count(left,solve(r,pol));",
            )
        full_src = s + f'\n#include "{name}.cpp"\n'

    subprocess.run(
        ["g++", *base_flags, "-fopenmp", *inc_flags, "-x", "c++", "-", "-o", str(out_path)],
        input=full_src.encode(),
        check=True,
    )


def main() -> None:
    assert len(sys.argv) in (2, 3), "usage: python3 build.py <target|all> [out_path_or_dir]"
    name = sys.argv[1]
    assert name in TARGETS, f"target must be one of {TARGETS}"
    if name == "all":
        out_dir = Path(sys.argv[2]) if len(sys.argv) == 3 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        for t in TARGETS:
            if t == "all":
                continue
            dest = out_dir / ("exact" if t == "full" else t)
            build_one(t, dest)
            print(f"built {dest}")
    else:
        dest = Path(sys.argv[2]) if len(sys.argv) == 3 else Path("exact" if name == "full" else name)
        build_one(name, dest)


if __name__ == "__main__":
    main()
