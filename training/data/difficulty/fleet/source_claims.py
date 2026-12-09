import os


def acquire_claim(claim, rank):
    try:
        return int(claim.read_text()) == rank
    except FileNotFoundError:
        pass

    # 每次领取使用独立文件，发布后删除临时名称。
    pending = claim.with_name(f'.{rank:03d}.pending')
    pending.unlink(missing_ok=True)
    pending.write_text(str(rank))
    try:
        os.link(pending, claim)
    except FileExistsError:
        return int(claim.read_text()) == rank
    finally:
        pending.unlink()
    return True
