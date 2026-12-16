# -*- coding: utf-8 -*-
"""从 gold 金镜像克隆 6 台角色 VM：A / Router / P / B / C / D。

拓扑（NIC0=ens192, NIC1=ens224）：
  vmA  : ens192(NAT/VMnet8)      192.168.199.100/24  默认路由经路由器 .3
  vmR  : ens192(hostonly/VMnet1) 192.168.52.2/24   （交换机 LAN 侧）
         ens224(NAT/VMnet8)      192.168.199.3/24    默认路由经 NAT 网关 .2；开启转发+MASQUERADE
  vmP/B/C/D : ens192(hostonly)   192.168.52.10~13/24 默认路由经路由器 .2
"""
import os
import subprocess
import shutil

VMSETUP = r"E:\vm_setup"
VMS = os.path.join(VMSETUP, "vms")
GOLD_DISK = os.path.join(VMSETUP, "gold", "disk.vmdk")
PUBKEY = open(os.path.join(VMSETUP, "keys", "vmkey.pub")).read().strip()

MKISOFS = r"F:\mkisofs.exe"

BASE_VMX = """.encoding = "UTF-8"
displayname = "{name}"
guestos = "ubuntu-64"
virtualhw.version = "16"
config.version = "8"
numvcpus = "1"
memsize = "1024"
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
uuid.action = "create"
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
{nics}
powerType.powerOff = "soft"
powerType.reset = "soft"
powerType.suspend = "soft"
"""

NIC = """ethernet{n}.present = "TRUE"
ethernet{n}.virtualDev = "vmxnet3"
ethernet{n}.connectionType = "{ctype}"
ethernet{n}.startConnected = "TRUE"
ethernet{n}.addressType = "generated"
"""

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
%s"""

ROUTER_RUNCMD = """runcmd:
  - sed -i 's/^#\\?net.ipv4.ip_forward.*/net.ipv4.ip_forward=1/' /etc/sysctl.conf
  - sysctl -w net.ipv4.ip_forward=1
  - iptables -t nat -A POSTROUTING -o ens224 -j MASQUERADE
"""

# —— 每台 VM 的网络配置（cloud-init v2, 使用真实网卡名 ens192/ens224）——
NET_A = """version: 2
ethernets:
  ens192:
    addresses: [192.168.199.100/24]
    nameservers:
      addresses: [223.5.5.5, 114.114.114.114]
    routes:
      - to: default
        via: 192.168.199.3
"""

NET_R = """version: 2
ethernets:
  ens192:
    addresses: [192.168.52.2/24]
  ens224:
    addresses: [192.168.199.3/24]
    nameservers:
      addresses: [223.5.5.5, 114.114.114.114]
    routes:
      - to: default
        via: 192.168.199.2
"""

NET_LAN = """version: 2
ethernets:
  ens192:
    addresses: [192.168.52.%d/24]
    nameservers:
      addresses: [223.5.5.5]
    routes:
      - to: default
        via: 192.168.52.2
"""

SPEC = {
    # name: (nic list [(id, ctype)], network-config, is_router)
    "vmA": ([(0, "nat")], NET_A, False),
    "vmR": ([(0, "hostonly"), (1, "nat")], NET_R, True),
    "vmP": ([(0, "hostonly")], NET_LAN % 10, False),
    "vmB": ([(0, "hostonly")], NET_LAN % 11, False),
    "vmC": ([(0, "hostonly")], NET_LAN % 12, False),
    "vmD": ([(0, "hostonly")], NET_LAN % 13, False),
}


def write(path, content):
    with open(path, "w", newline="\n") as f:
        f.write(content)


def build(name, nics, netcfg, is_router):
    d = os.path.join(VMS, name)
    os.makedirs(d, exist_ok=True)
    disk = os.path.join(d, "disk.vmdk")
    if not os.path.exists(disk):
        shutil.copyfile(GOLD_DISK, disk)

    ud = USER_DATA % (PUBKEY, ROUTER_RUNCMD if is_router else "")
    seed = os.path.join(d, "seed")
    os.makedirs(seed, exist_ok=True)
    write(os.path.join(seed, "user-data"), ud)
    write(os.path.join(seed, "meta-data"),
          "instance-id: iid-%s\nlocal-hostname: %s\n" % (name, name))
    write(os.path.join(seed, "network-config"), netcfg)
    subprocess.run([MKISOFS, "-quiet", "-o", os.path.join(d, "seed.iso"),
                    "-V", "cidata", "-J", "-r", "user-data", "meta-data",
                    "network-config"], cwd=seed, check=True)

    nic_txt = "".join(NIC.format(n=n, ctype=t) for n, t in nics)
    write(os.path.join(d, name + ".vmx"), BASE_VMX.format(name=name, nics=nic_txt))
    print("built", name)


os.makedirs(VMS, exist_ok=True)
for name, (nics, netcfg, is_router) in SPEC.items():
    build(name, nics, netcfg, is_router)
print("all VMs built")
