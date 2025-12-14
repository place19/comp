def cfg_to_markdown(data):
    dumped = yaml_dump_pretty(data)
    return "# Configuration\n```yaml\n" + dumped + "```\n"


def yaml_dump_pretty(data) -> str:
    import yaml

    class _PrettyDumper(yaml.SafeDumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)

    return yaml.dump(
        data,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        Dumper=_PrettyDumper,
    )


def flops_dict_to_markdown(stats_dict: dict) -> str:
    """
    계층 구조:
    {
        "Encoder": {
            "encoder_transformer_0": {
                "Q_linear": {"Mul": int, "Add": int, "Param": int},
                ...
            },
            ...
        },
        "Decoder": {
            ...
        }
    }
    이런식의 dict를 받아서
    Block/Module level 연산을 Markdown 테이블문자열을 반환한다.
    """

    lines = []
    lines.append("# Model Profile")
    lines.append("| Block | Module | Mul | Add | FLOPs | Param |")
    lines.append("|---|---|---:|---:|---:|---:|")

    for block_name, modules in stats_dict.items():
        block_mul = 0
        block_add = 0
        block_param = 0

        for module_name, layers in modules.items():
            module_mul = 0
            module_add = 0
            module_param = 0

            for _, vals in layers.items():
                m = int(vals.get("Mul", 0))
                a = int(vals.get("Add", 0))
                p = int(vals.get("Param", 0))

                module_mul += m
                module_add += a
                module_param += p

            module_flops = module_mul + module_add

            block_mul += module_mul
            block_add += module_add
            block_param += module_param

            lines.append(
                f"| {block_name} | {module_name} | "
                f"{module_mul:,} | {module_add:,} | {module_flops:,} | {module_param:,} |"
            )

        block_flops = block_mul + block_add
        lines.append(
            f"| **{block_name}** | **Total** | "
            f"**{block_mul:,}** | **{block_add:,}** | **{block_flops:,}** | **{block_param:,}** |"
        )

    return "\n".join(lines)


def make_compact_flops_dict(
    stats_dict: dict,
    include_flops: bool = True,
    use_commas: bool = True,
) -> dict:
    """
    원래 구조:
        Block -> Module -> Layer -> {"Mul": int, "Add": int, "Param": int}
    를
        Block -> Module -> Layer -> "M=..., A=..., F=..., P=..."
    같이 leaf가 한줄짜리 string 구조로 변환.
    """

    def fmt(x: int) -> str:
        return f"{x:,}" if use_commas else str(x)

    compact = {}
    for block, modules in stats_dict.items():
        compact[block] = {}
        for module, layers in modules.items():
            compact[block][module] = {}
            for layer, vals in layers.items():
                m = int(vals.get("Mul", 0))
                a = int(vals.get("Add", 0))
                p = int(vals.get("Param", 0))
                f = m + a

                if include_flops:
                    s = f"M={fmt(m)}, A={fmt(a)}, F={fmt(f)}, P={fmt(p)}"
                else:
                    s = f"M={fmt(m)}, A={fmt(a)}, P={fmt(p)}"

                compact[block][module][layer] = s
    return compact


def profile_totals(stats_dict: dict) -> dict:
    total_mul = 0
    total_add = 0
    total_param = 0

    for _, modules in (stats_dict or {}).items():
        if not isinstance(modules, dict):
            continue
        for _, layers in modules.items():
            if not isinstance(layers, dict):
                continue
            for _, vals in layers.items():
                if not isinstance(vals, dict):
                    continue
                total_mul += int(vals.get("Mul", 0))
                total_add += int(vals.get("Add", 0))
                total_param += int(vals.get("Param", 0))

    return {
        "Mul": total_mul,
        "Add": total_add,
        "FLOPs": total_mul + total_add,
        "Param": total_param,
    }

