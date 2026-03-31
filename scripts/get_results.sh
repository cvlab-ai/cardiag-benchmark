#!/bin/bash
source .cred
scp -r "$LOGIN@$IP:ucnet/logs" .
