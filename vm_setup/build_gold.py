# -*- coding: utf-8 -*-
"""构建金镜像 VM（gold）：用于预装 numpy 等软件包，随后磁盘被克隆为 6 台角色 VM。"""
import os
import subprocess

VMSETUP = r"E:\vm_setup"
PUBKEY = open(os.path.join(VMSETUP, "keys", "vmkey.pub")).read().strip()

GOLD = os.path.join(VMSETUP, "gold")
BASE = os.path.join(VMSETUP, "base", "base")

os.makedirs(GOLD, exist_ok=True)

USER_DATA = """#cloud-config
users:
  - name: ubuntu
    plain_text_passwd: ubuntu2026
    lock_passwd: false
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - %s
ssh_pwauth: true
package_update: true
packages: [python3-numpy, iperf3, tcpdump]
""" % PUBKEY

META_DATA = """instance-id: iid-gold
local-hostname: gold
"""

NETWORK_CONFIG = """version: 2
ethernets:
  eth0:
    dhcp4: true
  eth1:
    addresses: [192.168.52.200/24]
"""

# seed ISO
seed_dir = os.path.join(GOLD, "seed")
os.makedirs(seed_dir, exist_ok=True)
for name, content in (("user-data", USER_DATA), ("meta-data", META_DATA),
                      ("network-config", NETWORK_CONFIG)):
    with open(os.path.join(seed_dir, name), "w", newline="\n") as f:
        f.write(content)

subprocess.run([r"F:\mkisofs.exe", "-quiet", "-o", os.path.join(GOLD, "seed.iso"),
                "-V", "cidata", "-J", "-r", "user-data", "meta-data",
                "network-config"], cwd=seed_dir, check=True)

# 磁盘复制（grow 生成的稀疏盘，直接 copy 保留稀疏特性）
disk = os.path.join(GOLD, "disk.vmdk")
if not os.path.exists(disk):
    subprocess.run(["robocopy", BASE, GOLD, "base-disk1.vmdk", "/njh", "/njs"],
                   check=False)

vmx = """.encoding = "UTF-8"
displayname = "gold"
guestos = "ubuntu-64"
virtualhw.version = "16"
config.version = "8"
numvcpus = "2"
memsize = "1536"
pciBridge0.present = "TRUE"
pciBridge4.present = "TRUE"
pciBridge4.virtualDev = "pcieRootPort"
pciBridge4.functions = "8"
pciBridge5.present = "TRUE"
pciBridge5.virtualDev = "pcieRootPort"
pciBridge5.functions = "8"
pciBridge6.present = "TRUE"
pciBridge6.virtualDev = "pcieRootPort"
pciBridge6.functions = "8"
pciBridge7.present = "TRUE"
pciBridge7.virtualDev = "pcieRootPort"
pciBridge7.functions = "8"
vmci0.present = "TRUE"
floppy0.present = "FALSE"
serial0.present = "FALSE"
scsi0.present = "TRUE"
scsi0.virtualDev = "pvscsi"
scsi0:0.present = "TRUE"
scsi0:0.deviceType = "disk"
scsi0:0.fileName = "disk.vmdk"
ide1:0.present = "TRUE"
ide1:0.deviceType = "cdrom-image"
ide1:0.fileName = "seed.iso"
ide1:0.startConnected = "TRUE"
firmware = "bios"
ethernet0.present = "TRUE"
ethernet0.virtualDev = "vmxnet3"
ethernet0.connectionType = "nat"
ethernet0.startConnected = "TRUE"
ethernet0.addressType = "generated"
ethernet1.present = "TRUE"
ethernet1.virtualDev = "vmxnet3"
ethernet1.connectionType = "hostonly"
ethernet1.startConnected = "TRUE"
ethernet1.addressType = "generated"
powerType.powerOff = "soft"
powerType.reset = "soft"
powerType.suspend = "soft"
"""

with open(os.path.join(GOLD, "gold.vmx"), "w", newline="\n") as f:
    f.write(vmx)

print("gold VM built at", GOLD)
