"""Read-only verification of a deleted microprobe stack by its original stack ID."""
import argparse
import json
import os
import re
import subprocess


def inspect(*arguments):
    response = subprocess.run(
        ["aws", "--region", "us-east-2", "--output", "json", *arguments],
        capture_output=True, text=True, timeout=30, check=True,
        env=dict(os.environ, AWS_PAGER=""),
    )
    return json.loads(response.stdout)


def function_arn(stack_id):
    match = re.fullmatch(r"arn:aws:cloudformation:us-east-2:(\d{12}):stack/"
                         r"(bmlx-probe-[a-z0-9-]{1,40})/[a-fA-F0-9-]{36}", stack_id)
    if not match:
        raise ValueError("expected original Ohio microprobe stack ARN")
    account, name = match.groups()
    return f"arn:aws:lambda:us-east-2:{account}:function:{name}"


def verify(stack_id, read=inspect):
    arn = function_arn(stack_id)
    account, _, name = arn.split(":")[4:]
    if read("sts", "get-caller-identity")["Account"] != account:
        raise ValueError("wrong account")
    stack, = read("cloudformation", "describe-stacks", "--stack-name", stack_id)["Stacks"]
    if stack["StackId"] != stack_id or stack["StackStatus"] != "DELETE_COMPLETE":
        raise ValueError("stack deletion unconfirmed")
    resources = read("cloudformation", "list-stack-resources", "--stack-name", stack_id)["StackResourceSummaries"]
    ids = {r["LogicalResourceId"]: r["PhysicalResourceId"] for r in resources}
    if (ids.keys() != {"Function", "Bucket", "TransportPolicy", "Role", "Logs"}
            or any(r["ResourceStatus"] != "DELETE_COMPLETE" for r in resources)
            or ids["Function"] != name or ids["Logs"] != "/aws/lambda/" + name):
        raise ValueError("incomplete or retained stack resources")
    # AWS CLI automatic pagination applies. An API/authentication error must
    # propagate, never masquerade as a successful empty inventory.
    inventories = (
        ("Function", "FunctionName", read("lambda", "list-functions")["Functions"]),
        ("Bucket", "Name", read("s3api", "list-buckets")["Buckets"]),
        ("Role", "RoleName", read("iam", "list-roles")["Roles"]),
        ("Logs", "logGroupName", read("logs", "describe-log-groups",
                                      "--log-group-name-prefix", ids["Logs"])["logGroups"]),
    )
    for resource, key, inventory in inventories:
        if any(item[key] == ids[resource] for item in inventory):
            raise ValueError(f"residual {resource}")
    return {"stack_id": stack_id, "stack_status": "DELETE_COMPLETE", "verified_absent": ids}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack_id")
    print(json.dumps(verify(parser.parse_args().stack_id), indent=2))
