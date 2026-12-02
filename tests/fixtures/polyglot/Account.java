package com.bank.core;

import com.bank.audit.AuditLog;
import java.util.List;

/**
 * A bank account.
 */
public class Account extends BaseEntity implements Auditable, Comparable<Account> {
    private long balance;

    public Account(long initial) {
        this.balance = initial;
    }

    @Override
    public void deposit(long amount) {
        validate(amount);
        AuditLog.record(new Entry(amount));
        balance += amount;
    }

    abstract void pending();

    interface Auditable {
        void audit();
    }

    enum Kind { CHECKING, SAVINGS }
}
